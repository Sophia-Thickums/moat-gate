// moat_gate — the wavefront gate MOAT does not run.
//
// AMD's MOAT pipeline validates CUDA->HIP ports on MI200/300/350 (wave64) and
// RX 7000/9000 + MI450 (wave32). gfx900 — Vega, the MI25, the WX 9100 — is in
// no gate. This harness is the missing gate, and it is built to the standard
// AMD states at the top of its own repo: a compile is not evidence. Every
// result here is a value compared against an expected value computed
// independently, and one test is designed to fail so the gate proves it can.
//
// Vulkan compute rather than HIP because no current ROCm release carries
// gfx900 kernels; the same SPIR-V runs on RDNA4 unchanged.
//
// Modes:
//   moat_gate                 probe + saxpy at each card's default wave
//   moat_gate --caps [--json] min/max subgroup size, stages, default wave
//   moat_gate --list          AMD's wavefront references -> test or reason
//   moat_gate --all [--json]  every test x every width x every card, as a matrix
//
// Exit codes: 0 = the gate holds; 1 = a test produced an unexpected result
// (including the negative control passing at a width where it must fail);
// 2 = the harness itself could not run.

use ash::vk;
use std::ffi::CStr;
use std::ptr;

const WAVE_PROBE_SPV: &[u8] = include_bytes!("wave_probe.spv");
const SAXPY_SPV: &[u8] = include_bytes!("saxpy.spv");
const SHUFFLE_SPV: &[u8] = include_bytes!("shuffle.spv");
const NEG32_SPV: &[u8] = include_bytes!("neg32.spv");
const NEG32_FIXED_SPV: &[u8] = include_bytes!("neg32_fixed.spv");
const SOFTMAX_SPV: &[u8] = include_bytes!("softmax.spv");
const SM_ROWS: u32 = 64;
const SM_COLS: u32 = 256;
const SAXPY_N: u32 = 1 << 20;
const SHUFFLE_N: u32 = 256;

type BoxErr = Box<dyn std::error::Error>;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Default,
    Caps,
    List,
    All,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json = args.iter().any(|a| a == "--json");
    let min_devices: usize = args
        .iter()
        .position(|a| a == "--min-devices")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    // Default: whatever widths the cards themselves offer (union). Pin it with
    // --require-widths when a specific set must be covered.
    let require_widths: Option<Vec<u32>> = args
        .iter()
        .position(|a| a == "--require-widths")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect());
    let mode = if args.iter().any(|a| a == "--caps") {
        Mode::Caps
    } else if args.iter().any(|a| a == "--list") {
        Mode::List
    } else if args.iter().any(|a| a == "--all") {
        Mode::All
    } else {
        Mode::Default
    };

    if mode == Mode::List {
        print_list();
        return;
    }

    match unsafe { run(mode, json, min_devices, require_widths.as_deref()) } {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("moat_gate: {e}");
            std::process::exit(2);
        }
    }
}

/// AMD's wavefront-bearing reference files, and what this harness can and
/// cannot express in Vulkan. A reference that is HIP-API-specific is named as
/// such rather than pretended to be covered.
fn print_list() {
    let rows: &[(&str, &str)] = &[
        ("faults-wavefront", "probe, shuffle, neg32"),
        ("faults-memory-streams", "saxpy (coherence via host-visible round trip)"),
        ("faults-numerics", "saxpy (float compare, stated tolerance)"),
        ("faults-textures-interop", "not expressible in Vulkan compute (HIP texture objects)"),
        ("libraries", "not expressible in Vulkan (rocBLAS/hipBLASLt substitutions)"),
        ("no-hip-equivalent", "not expressible in Vulkan (API surface, not shader behaviour)"),
        ("build-cmake-link", "not expressible in Vulkan (build system)"),
        ("build-headers-macros", "not expressible in Vulkan (compile-time)"),
        ("linux-host-setup", "not expressible in Vulkan (driver install)"),
        ("windows", "not expressible in Vulkan (platform)"),
        ("naming", "not expressible in Vulkan (terminology)"),
        ("platform-limits", "partly: --caps reports subgroup limits"),
        ("assess-existing-support", "not expressible in Vulkan (port triage)"),
        ("strategy-a-cmake", "not expressible in Vulkan (build strategy)"),
        ("strategy-b-torch", "not expressible in Vulkan (build strategy)"),
        ("diagnosis", "not expressible in Vulkan (method)"),
        ("upstream-sync", "not expressible in Vulkan (process)"),
        ("validation", "the gate itself: --all"),
    ];
    println!("{:<28} {}", "AMD reference", "covered by");
    println!("{}", "-".repeat(78));
    for (r, t) in rows {
        println!("{:<28} {}", r, t);
    }
}

unsafe fn run(
    mode: Mode,
    json: bool,
    min_devices: usize,
    require_widths: Option<&[u32]>,
) -> Result<i32, BoxErr> {
    let entry = ash::Entry::load()?;
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"moat_gate")
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let instance_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = entry.create_instance(&instance_ci, None)?;

    let phys_devices = instance.enumerate_physical_devices()?;
    if phys_devices.is_empty() {
        return Err("no Vulkan devices".into());
    }

    let mut caps: Vec<Caps> = Vec::new();
    for &phys in &phys_devices {
        caps.push(query_caps(&instance, phys));
    }

    // A gate that can pass vacuously is not a gate. Too few devices, or a
    // narrower set of widths than the run is required to cover, fails here.
    let mut vacuity: Vec<String> = Vec::new();
    // Vulkan requires subgroupSize to be a power of two, and the reduction
    // loops depend on it. Checked rather than trusted: a device that violates
    // the spec should fail loudly, not compute a wrong answer quietly.
    for c in &caps {
        if !c.default_wave.is_power_of_two() {
            vacuity.push(format!(
                "{} reports subgroupSize {} — not a power of two, which Vulkan requires",
                c.name, c.default_wave
            ));
        }
    }
    if caps.len() < min_devices {
        vacuity.push(format!(
            "only {} Vulkan device(s) enumerated; at least {min_devices} required",
            caps.len()
        ));
    }

    if mode == Mode::Caps {
        if json {
            println!("[");
            for (i, c) in caps.iter().enumerate() {
                let comma = if i + 1 < caps.len() { "," } else { "" };
                println!("  {}{}", c.to_json(), comma);
            }
            println!("]");
        } else {
            println!(
                "{:<44} {:>7} {:>5} {:>5} {:>10} {:>6}",
                "device", "default", "min", "max", "req-stages", "ctrl"
            );
            println!("{}", "-".repeat(86));
            for c in &caps {
                println!(
                    "{:<44} {:>7} {:>5} {:>5} {:>10} {:>6}",
                    truncate(&c.name, 44),
                    c.default_wave,
                    c.min,
                    c.max,
                    c.stages,
                    if c.control { "yes" } else { "no" }
                );
            }
        }
        instance.destroy_instance(None);
        return Ok(0);
    }

    // One row per (device, width, test).
    let mut rows: Vec<TestRow> = Vec::new();
    let mut gate_ok = true;

    for (i, &phys) in phys_devices.iter().enumerate() {
        let c = &caps[i];
        let widths = widths_for(c);

        let device = create_device(&instance, phys, c)?;
        let queue = device.get_device_queue(c.qfam, 0);
        let cmd_pool = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(c.qfam),
            None,
        )?;
        let dpool = device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&[vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(16)])
                .max_sets(16),
            None,
        )?;

        for &width in &widths {
            // MOAT_GATE_SKIP=<test> simulates a dropped row, so the coverage
            // check below can be shown to fail when a row goes missing.
            let skip = std::env::var("MOAT_GATE_SKIP").unwrap_or_default();
            let ctx = Ctx {
                device: &device,
                instance: &instance,
                phys,
                queue,
                cmd_pool,
                dpool,
            };

            let probe = run_probe(&ctx, width)?;
            let saxpy_err = run_saxpy(&ctx, width)?;
            let shuffle = run_shuffle(&ctx, width)?;
            let softmax = run_softmax(&ctx, width)?;
            let neg = run_neg32(&ctx, width)?;

            let saxpy_ok = saxpy_err.is_finite() && saxpy_err < 1e-2;
            let shuffle_ok = shuffle.1.is_finite() && shuffle.1 < 1e-3;
            let softmax_ok = softmax.0.is_finite() && softmax.0 <= 1e-5;
            // The negative control MUST fail above 32 lanes and MUST pass at 32.
            let neg_expected_fail = width > 32;
            let neg_ok = if neg_expected_fail { !neg.0 } else { neg.0 };

            if !(probe.0 && saxpy_ok && shuffle_ok && softmax_ok && neg_ok) {
                gate_ok = false;
            }

            if skip != "probe" {
            rows.push(TestRow {
                dev: i,
                device: c.name.clone(),
                width,
                test: "probe",
                result: probe.0,
                expected: true,
                detail: probe.1,
            });
            }
            if skip != "saxpy" {
            rows.push(TestRow {
                dev: i,
                device: c.name.clone(),
                width,
                test: "saxpy",
                result: saxpy_ok,
                expected: true,
                detail: format!("max abs err {:.3e}", saxpy_err),
            });
            }
            if skip != "shuffle" {
            rows.push(TestRow {
                dev: i,
                device: c.name.clone(),
                width,
                test: "shuffle",
                result: shuffle_ok,
                expected: true,
                detail: format!("{}", shuffle.0),
            });
            }
            if skip != "softmax" {
            rows.push(TestRow {
                dev: i,
                device: c.name.clone(),
                width,
                test: "softmax",
                result: softmax_ok,
                expected: true,
                detail: softmax.1,
            });
            }
            if skip != "neg32" {
            rows.push(TestRow {
                dev: i,
                device: c.name.clone(),
                width,
                test: "neg32",
                result: neg.0,
                expected: !neg_expected_fail,
                detail: neg.1,
            });
            }
        }

        device.destroy_descriptor_pool(dpool, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_device(None);
    }

    // MOAT_GATE_DUP=<test> duplicates a row, so the coverage check can be shown
    // to catch an unexpected extra row as well as a missing one.
    if let Ok(dup) = std::env::var("MOAT_GATE_DUP") {
        if let Some(r) = rows.iter().find(|r| r.test == dup).cloned() {
            rows.push(r);
        }
    }

    // Coverage. The expected row set is built from caps, independently of what
    // ran, so a dropped device, a skipped width or a test that never executed
    // fails the gate instead of shrinking it.
    let mut expected: Vec<(usize, String, u32, &'static str)> = Vec::new();
    for (i, c) in caps.iter().enumerate() {
        for w in widths_for(c) {
            for t in ["probe", "saxpy", "shuffle", "softmax", "neg32"] {
                expected.push((i, c.name.clone(), w, t));
            }
        }
    }
    // Required widths must actually appear somewhere in the matrix, otherwise a
    // driver that narrowed its reported range could shrink the gate to a pass.
    let required: Vec<u32> = match require_widths {
        Some(v) => v.to_vec(),
        None => {
            let mut u: Vec<u32> = caps.iter().flat_map(widths_for).collect();
            u.sort_unstable();
            u.dedup();
            u
        }
    };
    for w in &required {
        if !rows.iter().any(|r| r.width == *w) {
            vacuity.push(format!("required width {w} never ran on any device"));
        }
    }

    let mut missing: Vec<String> = Vec::new();
    for (dev, name, w, t) in &expected {
        let present = rows
            .iter()
            .filter(|r| r.dev == *dev && r.width == *w && r.test == *t)
            .count();
        if present != 1 {
            missing.push(format!("{name} / width {w} / {t}: {present} rows, expected 1"));
        }
    }
    if !missing.is_empty() || !vacuity.is_empty() {
        gate_ok = false;
    }

    if json {
        println!("[");
        for (i, r) in rows.iter().enumerate() {
            let comma = if i + 1 < rows.len() { "," } else { "" };
            println!("  {}{}", r.to_json(), comma);
        }
        println!("]");
    } else {
        println!(
            "{:<40} {:>5} {:<8} {:>7} {:>8}  {}",
            "device", "wave", "test", "result", "expected", "detail"
        );
        println!("{}", "-".repeat(110));
        for r in &rows {
            println!(
                "{:<40} {:>5} {:<8} {:>7} {:>8}  {}",
                truncate(&r.device, 40),
                r.width,
                r.test,
                if r.result { "PASS" } else { "FAIL" },
                if r.expected { "PASS" } else { "FAIL" },
                r.detail
            );
        }
        println!();
        for v in &vacuity {
            println!("vacuity: {v}");
        }
        if !vacuity.is_empty() {
            gate_ok = false;
        }
        if missing.is_empty() {
            println!("coverage: {} expected rows, {} present", expected.len(), rows.len());
        } else {
            println!("coverage: {} expected rows, {} present — MISSING:", expected.len(), rows.len());
            for m in &missing {
                println!("  {m}");
            }
        }
        if gate_ok {
            println!("GATE: PASS — every test produced its expected result, including the negative control's failure.");
        } else {
            println!("GATE: FAIL — an unexpected result above.");
        }
    }

    instance.destroy_instance(None);
    Ok(if gate_ok { 0 } else { 1 })
}

/// Widest-to-narrowest set of widths a card can actually be asked for.
fn widths_for(c: &Caps) -> Vec<u32> {
    if c.control {
        let mut w: Vec<u32> = Vec::new();
        if c.min <= 32 && 32 <= c.max {
            w.push(32);
        }
        if c.min <= 64 && 64 <= c.max && !w.contains(&64) {
            w.push(64);
        }
        if w.is_empty() {
            w.push(c.default_wave);
        }
        w
    } else {
        vec![c.default_wave]
    }
}

struct Caps {
    name: String,
    default_wave: u32,
    min: u32,
    max: u32,
    stages: String,
    control: bool,
    qfam: u32,
}

impl Caps {
    fn to_json(&self) -> String {
        format!(
            r#"{{"device":"{}","default_wave":{},"min":{},"max":{},"required_stages":"{}","control":{}}}"#,
            self.name.replace('"', "'"),
            self.default_wave,
            self.min,
            self.max,
            self.stages,
            self.control
        )
    }
}

#[derive(Clone)]
struct TestRow<'a> {
    dev: usize,
    device: String,
    width: u32,
    test: &'a str,
    result: bool,
    expected: bool,
    detail: String,
}

impl TestRow<'_> {
    fn to_json(&self) -> String {
        format!(
            r#"{{"device":"{}","width":{},"test":"{}","result":"{}","expected":"{}","detail":"{}"}}"#,
            self.device.replace('"', "'"),
            self.width,
            self.test,
            if self.result { "PASS" } else { "FAIL" },
            if self.expected { "PASS" } else { "FAIL" },
            self.detail.replace('"', "'")
        )
    }
}

struct Ctx<'a> {
    device: &'a ash::Device,
    instance: &'a ash::Instance,
    phys: vk::PhysicalDevice,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    dpool: vk::DescriptorPool,
}

unsafe fn query_caps(instance: &ash::Instance, phys: vk::PhysicalDevice) -> Caps {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    instance.get_physical_device_properties2(phys, &mut props2);
    let name = props2
        .properties
        .device_name_as_c_str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "<unnamed>".into());
    let default_wave = subgroup.subgroup_size;

    let mut size_ctl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props3 = vk::PhysicalDeviceProperties2::default().push_next(&mut size_ctl);
    instance.get_physical_device_properties2(phys, &mut props3);

    let mut features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut features);
    instance.get_physical_device_features2(phys, &mut f2);

    let mut stage_bits: Vec<&str> = Vec::new();
    if size_ctl.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        stage_bits.push("compute");
    }
    if size_ctl.required_subgroup_size_stages.contains(vk::ShaderStageFlags::VERTEX) {
        stage_bits.push("vertex");
    }
    if size_ctl.required_subgroup_size_stages.contains(vk::ShaderStageFlags::FRAGMENT) {
        stage_bits.push("fragment");
    }
    let qfam = instance
        .get_physical_device_queue_family_properties(phys)
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .unwrap_or(0) as u32;

    Caps {
        name,
        default_wave,
        min: size_ctl.min_subgroup_size,
        max: size_ctl.max_subgroup_size,
        stages: if stage_bits.is_empty() {
            "none".into()
        } else {
            stage_bits.join(",")
        },
        control: features.subgroup_size_control != 0
            && size_ctl
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE),
        qfam,
    }
}

unsafe fn create_device(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    c: &Caps,
) -> Result<ash::Device, BoxErr> {
    let priorities = [1.0f32];
    let queue_ci = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(c.qfam)
        .queue_priorities(&priorities)];
    let mut ci = vk::DeviceCreateInfo::default().queue_create_infos(&queue_ci);
    let mut ssc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
        .subgroup_size_control(c.control)
        .compute_full_subgroups(c.control);
    if c.control {
        ci = ci.push_next(&mut ssc);
    }
    Ok(instance.create_device(phys, &ci, None)?)
}

/// Pipeline with an optional required subgroup size.
unsafe fn pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
    width: Option<u32>,
) -> Result<vk::Pipeline, BoxErr> {
    let module = shader_module(device, spv)?;
    let entry = CStr::from_bytes_with_nul(b"main\0")?;
    let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(width.unwrap_or(0));
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    if width.is_some() {
        stage = stage.push_next(&mut req);
    }
    let ci = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipes = match device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) {
        Ok(p) => p,
        Err((_, e)) => {
            device.destroy_shader_module(module, None);
            return Err(format!("pipeline creation failed: {e:?}").into());
        }
    };
    device.destroy_shader_module(module, None);
    Ok(pipes[0])
}

fn layout_for(
    device: &ash::Device,
    n_bindings: u32,
    push: bool,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout), BoxErr> {
    let _ = push;
    let binds: Vec<vk::DescriptorSetLayoutBinding> = (0..n_bindings)
        .map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let dsl = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds),
            None,
        )?
    };
    let layouts = [dsl];
    let pcs = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(8)];
    let pl = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(&pcs),
            None,
        )?
    };
    Ok((dsl, pl))
}

unsafe fn buffer(ctx: &Ctx, size: usize) -> Result<(vk::Buffer, vk::DeviceMemory), BoxErr> {
    let buf = ctx.device.create_buffer(
        &vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE),
        None,
    )?;
    let req = ctx.device.get_buffer_memory_requirements(buf);
    let mem_props = ctx.instance.get_physical_device_memory_properties(ctx.phys);
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut idx = None;
    for i in 0..mem_props.memory_type_count {
        if req.memory_type_bits & (1 << i) != 0
            && mem_props.memory_types[i as usize].property_flags.contains(want)
        {
            idx = Some(i);
            break;
        }
    }
    let idx = idx.ok_or("no host-visible memory type")?;
    let mem = ctx.device.allocate_memory(
        &vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(idx),
        None,
    )?;
    ctx.device.bind_buffer_memory(buf, mem, 0)?;
    Ok((buf, mem))
}

unsafe fn set_for(
    ctx: &Ctx,
    dsl: vk::DescriptorSetLayout,
    bufs: &[vk::Buffer],
    sizes: &[usize],
) -> Result<vk::DescriptorSet, BoxErr> {
    let sets = ctx.device.allocate_descriptor_sets(
        &vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(ctx.dpool)
            .set_layouts(&[dsl]),
    )?;
    let set = sets[0];
    let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
        .iter()
        .zip(sizes)
        .map(|(b, s)| {
            [vk::DescriptorBufferInfo::default()
                .buffer(*b)
                .offset(0)
                .range(*s as u64)]
        })
        .collect();
    let writes: Vec<vk::WriteDescriptorSet> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        })
        .collect();
    ctx.device.update_descriptor_sets(&writes, &[]);
    Ok(set)
}

unsafe fn record(
    ctx: &Ctx,
    f: impl FnOnce(vk::CommandBuffer),
) -> Result<vk::CommandBuffer, BoxErr> {
    let cmd = ctx.device.allocate_command_buffers(
        &vk::CommandBufferAllocateInfo::default()
            .command_pool(ctx.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1),
    )?[0];
    ctx.device.begin_command_buffer(
        cmd,
        &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
    )?;
    f(cmd);
    ctx.device.end_command_buffer(cmd)?;
    Ok(cmd)
}

unsafe fn submit(ctx: &Ctx, cmd: vk::CommandBuffer) -> Result<(), BoxErr> {
    let cmds = [cmd];
    ctx.device.queue_submit(
        ctx.queue,
        &[vk::SubmitInfo::default().command_buffers(&cmds)],
        vk::Fence::null(),
    )?;
    ctx.device.queue_wait_idle(ctx.queue)?;
    Ok(())
}

unsafe fn run_probe(ctx: &Ctx, width: u32) -> Result<(bool, String), BoxErr> {
    let (dsl, pl) = layout_for(ctx.device, 1, false)?;
    let pipe = pipeline(ctx.device, pl, WAVE_PROBE_SPV, Some(width))?;
    let (buf, mem) = buffer(ctx, 6 * 4)?;
    let set = set_for(ctx, dsl, &[buf], &[6 * 4])?;
    let cmd = record(ctx, |cb| {
        ctx.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        ctx.device
            .cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
        ctx.device.cmd_dispatch(cb, 1, 1, 1);
    })?;
    submit(ctx, cmd)?;
    let w = read_u32(ctx.device, mem, 6);
    let (size, sum, count, x, y) = (w[0], w[5], w[2], w[3], w[4]);
    // MOAT_GATE_FAKE_SIZE simulates a driver that ignored the requested width:
    // the expectation is shifted, and the row must fail.
    let fake: u32 = std::env::var("MOAT_GATE_FAKE_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let width = width + fake;
    let want_count = width.min(40);
    let want_x = width.min(32);
    let want_y = if width > 32 { 8 } else { 0 };
    let mut ok = true;
    let mut detail = String::new();
    let mut chk = |label: &str, got: u32, want: u32, detail: &mut String, ok: &mut bool| {
        if got != want {
            *ok = false;
            detail.push_str(&format!("{label} got {got} want {want}; "));
        }
    };
    chk("size", size, width, &mut detail, &mut ok);
    chk("sum", sum, width, &mut detail, &mut ok);
    chk("ballot-count", count, want_count, &mut detail, &mut ok);
    chk("ballot-x", x, want_x, &mut detail, &mut ok);
    chk("ballot-y", y, want_y, &mut detail, &mut ok);
    if ok {
        detail = format!("size {size}, ballot spans {} word(s), count {count}", if width > 32 { 2 } else { 1 });
    }
    ctx.device.destroy_pipeline(pipe, None);
    ctx.device.destroy_pipeline_layout(pl, None);
    ctx.device.destroy_descriptor_set_layout(dsl, None);
    ctx.device.destroy_buffer(buf, None);
    ctx.device.free_memory(mem, None);
    Ok((ok, detail))
}

unsafe fn run_saxpy(ctx: &Ctx, width: u32) -> Result<f32, BoxErr> {
    let bytes = SAXPY_N as usize * 4;
    let (bx, mx) = buffer(ctx, bytes)?;
    let (by, my) = buffer(ctx, bytes)?;
    let (bo, mo) = buffer(ctx, bytes)?;
    let xv: Vec<f32> = (0..SAXPY_N).map(|i| i as f32 * 0.5).collect();
    let yv: Vec<f32> = (0..SAXPY_N).map(|i| 1.0 - i as f32 * 0.25).collect();
    write_f32(ctx.device, mx, &xv);
    write_f32(ctx.device, my, &yv);
    let (dsl, pl) = layout_for(ctx.device, 3, true)?;
    let pipe = pipeline(ctx.device, pl, SAXPY_SPV, Some(width))?;
    let set = set_for(ctx, dsl, &[bx, by, bo], &[bytes, bytes, bytes])?;
    let groups = SAXPY_N.div_ceil(256);
    let cmd = record(ctx, |cb| {
        ctx.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        ctx.device
            .cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
        let mut pc = [0u8; 8];
        pc[0..4].copy_from_slice(&2.5f32.to_ne_bytes());
        pc[4..8].copy_from_slice(&SAXPY_N.to_ne_bytes());
        ctx.device
            .cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        ctx.device.cmd_dispatch(cb, groups, 1, 1);
    })?;
    submit(ctx, cmd)?;
    let mut got = read_f32(ctx.device, mo, SAXPY_N as usize);
    // MOAT_GATE_BAD=saxpy corrupts one output, proving the CPU comparison fails.
    if std::env::var("MOAT_GATE_BAD").map(|v| v == "saxpy").unwrap_or(false) {
        got[0] += 1.0;
    }
    let mut max_err = 0f32;
    for i in 0..SAXPY_N as usize {
        let want = 2.5 * xv[i] + yv[i];
        max_err = max_err.max((got[i] - want).abs());
    }
    ctx.device.destroy_pipeline(pipe, None);
    ctx.device.destroy_pipeline_layout(pl, None);
    ctx.device.destroy_descriptor_set_layout(dsl, None);
    for (b, m) in [(bx, mx), (by, my), (bo, mo)] {
        ctx.device.destroy_buffer(b, None);
        ctx.device.free_memory(m, None);
    }
    Ok(max_err)
}

unsafe fn run_shuffle(ctx: &Ctx, width: u32) -> Result<(String, f32), BoxErr> {
    let bytes = SHUFFLE_N as usize * 4;
    let (bi, mi) = buffer(ctx, bytes)?;
    let (bo, mo) = buffer(ctx, bytes)?;
    let vals: Vec<f32> = (0..SHUFFLE_N).map(|i| (i as f32) * 0.25 + 1.0).collect();
    write_f32(ctx.device, mi, &vals);
    let (dsl, pl) = layout_for(ctx.device, 2, true)?;
    let pipe = pipeline(ctx.device, pl, SHUFFLE_SPV, Some(width))?;
    let set = set_for(ctx, dsl, &[bi, bo], &[bytes, bytes])?;
    let cmd = record(ctx, |cb| {
        ctx.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        ctx.device
            .cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
        let mut pc = [0u8; 8];
        pc[0..4].copy_from_slice(&SHUFFLE_N.to_ne_bytes());
        ctx.device
            .cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        ctx.device.cmd_dispatch(cb, 1, 1, 1);
    })?;
    submit(ctx, cmd)?;
    let subgroups = (SHUFFLE_N / width) as usize;
    let mut got = read_f32(ctx.device, mo, subgroups.max(1));
    // MOAT_GATE_BAD=shuffle corrupts one subgroup total.
    if std::env::var("MOAT_GATE_BAD").map(|v| v == "shuffle").unwrap_or(false) {
        got[0] += 1.0;
    }
    // Compare each subgroup total against its own CPU reference, not just the
    // grand total: a sum that is close overall can still hide one wrong lane
    // group, which is exactly the fault a warp-level port introduces.
    let mut err = 0f32;
    for k in 0..subgroups {
        let lo = k * width as usize;
        let hi = ((k + 1) * width as usize).min(vals.len());
        let want_k: f32 = vals[lo..hi].iter().sum();
        err = err.max((got[k] - want_k).abs());
    }
    let got_sum: f32 = got.iter().sum();
    let want: f32 = vals.iter().sum();
    let detail = format!(
        "{} subgroups of {}: {} vs {} (max subgroup err {:.3e})",
        subgroups, width, got_sum, want, err
    );
    ctx.device.destroy_pipeline(pipe, None);
    ctx.device.destroy_pipeline_layout(pl, None);
    ctx.device.destroy_descriptor_set_layout(dsl, None);
    for (b, m) in [(bi, mi), (bo, mo)] {
        ctx.device.destroy_buffer(b, None);
        ctx.device.free_memory(m, None);
    }
    Ok((detail, err))
}

/// Returns (passed, detail). "Passed" here means the kernel's value matched what
/// a 32-lane port would compute — which is the *fault* at any wider wave.
unsafe fn run_neg32(ctx: &Ctx, width: u32) -> Result<(bool, String), BoxErr> {
    let (dsl, pl) = layout_for(ctx.device, 1, false)?;
    // MOAT_GATE_NEG=fixed replaces the hardcoded-32 read with a correct count.
    // The gate must then FAIL, because a control that cannot fail is no control.
    let fixed = std::env::var("MOAT_GATE_NEG").map(|v| v == "fixed").unwrap_or(false);
    let spv = if fixed { NEG32_FIXED_SPV } else { NEG32_SPV };
    let pipe = pipeline(ctx.device, pl, spv, Some(width))?;
    let (buf, mem) = buffer(ctx, 4)?;
    let set = set_for(ctx, dsl, &[buf], &[4])?;
    let cmd = record(ctx, |cb| {
        ctx.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        ctx.device
            .cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
        ctx.device.cmd_dispatch(cb, 1, 1, 1);
    })?;
    submit(ctx, cmd)?;
    let got = read_u32(ctx.device, mem, 1)[0];
    let want = width.min(40);
    let matched = got == want;
    let detail = format!(
        "hardcoded-32 read {got} lanes; true count is {want} ({})",
        if matched { "no fault at this width" } else { "FAULT, as designed" }
    );
    ctx.device.destroy_pipeline(pipe, None);
    ctx.device.destroy_pipeline_layout(pl, None);
    ctx.device.destroy_descriptor_set_layout(dsl, None);
    ctx.device.destroy_buffer(buf, None);
    ctx.device.free_memory(mem, None);
    Ok((matched, detail))
}

/// A real port: the warp-reduction core of ggml's soft_max_f32, in GLSL.
/// Returns (max abs error against a CPU softmax, detail string).
unsafe fn run_softmax(ctx: &Ctx, width: u32) -> Result<(f32, String), BoxErr> {
    let bytes = (SM_ROWS * SM_COLS) as usize * 4;
    let (bi, mi) = buffer(ctx, bytes)?;
    let (bo, mo) = buffer(ctx, bytes)?;

    // Deterministic input: a spread of magnitudes that makes a missing max
    // subtraction overflow and a wrong reduction visibly wrong.
    // Silo's objection to the first version of this input, and she was right:
    // every row had the same spread (24.0) and only 832 distinct values, so an
    // implementation that simply deleted the row-max step would still produce a
    // sensible softmax — the test did not test what it claimed. The input now
    // varies the spread per row and deliberately includes rows whose values
    // exceed exp's f32 range, so a missing max subtraction overflows to inf.
    let mut x = vec![0f32; (SM_ROWS * SM_COLS) as usize];
    for r in 0..SM_ROWS as usize {
        let base = ((r as i32 * 37) % 200 - 100) as f32; // -100 .. 99
        let spread = 20.0 + ((r * 53) % 260) as f32; // 20 .. 279
        for c in 0..SM_COLS as usize {
            let t = ((r * 131 + c * 17) % 97) as f32 / 96.0; // 0..1, unique-ish per cell
            x[r * SM_COLS as usize + c] = base + t * spread;
        }
    }
    write_f32(ctx.device, mi, &x);

    let (dsl, pl) = layout_for(ctx.device, 2, true)?;
    let pipe = pipeline(ctx.device, pl, SOFTMAX_SPV, Some(width))?;
    let set = set_for(ctx, dsl, &[bi, bo], &[bytes, bytes])?;
    let cmd = record(ctx, |cb| {
        ctx.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        ctx.device
            .cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
        let mut pc = [0u8; 8];
        pc[0..4].copy_from_slice(&SM_COLS.to_ne_bytes());
        pc[4..8].copy_from_slice(&SM_ROWS.to_ne_bytes());
        ctx.device
            .cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        ctx.device.cmd_dispatch(cb, SM_ROWS, 1, 1);
    })?;
    submit(ctx, cmd)?;
    let mut got = read_f32(ctx.device, mo, (SM_ROWS * SM_COLS) as usize);
    if std::env::var("MOAT_GATE_BAD").map(|v| v == "softmax").unwrap_or(false) {
        got[0] += 1.0;
    }

    // CPU reference: same algorithm, independent code path.
    let mut want = vec![0f32; (SM_ROWS * SM_COLS) as usize];
    for r in 0..SM_ROWS as usize {
        let base = r * SM_COLS as usize;
        let m = x[base..base + SM_COLS as usize]
            .iter()
            .fold(f32::NEG_INFINITY, |a, b| a.max(*b));
        let mut sum = 0f32;
        for c in 0..SM_COLS as usize {
            let e = (x[base + c] - m).exp();
            want[base + c] = e;
            sum += e;
        }
        for c in 0..SM_COLS as usize {
            want[base + c] /= sum;
        }
    }
    let mut err = 0f32;
    let mut worst_row_sum_err = 0f32;
    for r in 0..SM_ROWS as usize {
        let base = r * SM_COLS as usize;
        let mut s = 0f32;
        for c in 0..SM_COLS as usize {
            err = err.max((got[base + c] - want[base + c]).abs());
            s += got[base + c];
        }
        worst_row_sum_err = worst_row_sum_err.max((s - 1.0).abs());
    }
    // MOAT_GATE_DUMP=<dir> writes the input and the GPU output so an
    // independent oracle (another language, another machine) can check them.
    if let Ok(dir) = std::env::var("MOAT_GATE_DUMP") {
        let _ = std::fs::create_dir_all(&dir);
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            let mut o = Vec::with_capacity(v.len() * 4);
            for f in v {
                o.extend_from_slice(&f.to_le_bytes());
            }
            o
        };
        let _ = std::fs::write(format!("{dir}/softmax_in.f32"), to_bytes(&x));
        let _ = std::fs::write(format!("{dir}/softmax_out.f32"), to_bytes(&got));
    }
    // Is this input actually sensitive to the row-max step? Compute the same
    // reference without the max subtraction. If that also lands within tolerance,
    // the test cannot distinguish a correct port from one that dropped the step,
    // and the row must fail whatever the GPU said.
    let mut maxless_diff = 0f32;
    let mut maxless_nonfinite = false;
    for r in 0..SM_ROWS as usize {
        let base = r * SM_COLS as usize;
        let mut sum = 0f32;
        let mut e = vec![0f32; SM_COLS as usize];
        for c in 0..SM_COLS as usize {
            e[c] = x[base + c].exp();
            sum += e[c];
        }
        for c in 0..SM_COLS as usize {
            let d = e[c] / sum - want[base + c];
            // NaN comparisons are false and f32::max silently picks the other
            // operand, so non-finite results are tracked explicitly.
            if !d.is_finite() {
                maxless_nonfinite = true;
            } else {
                maxless_diff = maxless_diff.max(d.abs());
            }
        }
    }
    let sensitive = maxless_nonfinite || maxless_diff > 1e-3;
    let detail = format!(
        "{SM_ROWS} rows x {SM_COLS} cols, max err {err:.3e}, row-sum {worst_row_sum_err:.3e}, max-step sensitivity {}{}",
        if maxless_nonfinite { "non-finite (overflow without the max step)".to_string() } else { format!("{maxless_diff:.3e}") },
        if sensitive { "" } else { " — TEST NOT SENSITIVE" }
    );
    let err = if sensitive { err } else { f32::INFINITY };

    ctx.device.destroy_pipeline(pipe, None);
    ctx.device.destroy_pipeline_layout(pl, None);
    ctx.device.destroy_descriptor_set_layout(dsl, None);
    for (b, m) in [(bi, mi), (bo, mo)] {
        ctx.device.destroy_buffer(b, None);
        ctx.device.free_memory(m, None);
    }
    Ok((err, detail))
}

unsafe fn shader_module(device: &ash::Device, spv: &[u8]) -> Result<vk::ShaderModule, BoxErr> {
    assert_eq!(spv.len() % 4, 0);
    let mut words = Vec::with_capacity(spv.len() / 4);
    for c in spv.chunks_exact(4) {
        words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(device.create_shader_module(
        &vk::ShaderModuleCreateInfo::default().code(&words),
        None,
    )?)
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n - 1).collect::<String>() + "…"
    }
}

unsafe fn write_f32(device: &ash::Device, mem: vk::DeviceMemory, data: &[f32]) {
    let p = device
        .map_memory(mem, 0, (data.len() * 4) as u64, vk::MemoryMapFlags::empty())
        .unwrap();
    ptr::copy_nonoverlapping(data.as_ptr(), p as *mut f32, data.len());
    device.unmap_memory(mem);
}

unsafe fn read_f32(device: &ash::Device, mem: vk::DeviceMemory, n: usize) -> Vec<f32> {
    let p = device
        .map_memory(mem, 0, (n * 4) as u64, vk::MemoryMapFlags::empty())
        .unwrap();
    let mut out = vec![0f32; n];
    ptr::copy_nonoverlapping(p as *const f32, out.as_mut_ptr(), n);
    device.unmap_memory(mem);
    out
}

unsafe fn read_u32(device: &ash::Device, mem: vk::DeviceMemory, n: usize) -> Vec<u32> {
    let p = device
        .map_memory(mem, 0, (n * 4) as u64, vk::MemoryMapFlags::empty())
        .unwrap();
    let mut out = vec![0u32; n];
    ptr::copy_nonoverlapping(p as *const u32, out.as_mut_ptr(), n);
    device.unmap_memory(mem);
    out
}
