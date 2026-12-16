//! Single synchronized Vulkan compute batch with coherent, shared host/device storage.
use ash::{vk, Device, Entry, Instance};
use neuro_core::Seed;
use neuro_ml::{Learner, Transition, PARAMETERS as N};
use std::{ffi::CStr, ptr::NonNull};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    device: Device,
    queue: vk::Queue,
    mem: vk::DeviceMemory,
    buf: vk::Buffer,
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pipe_layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    mapped: Option<NonNull<f32>>,
    len: usize,
    batch: usize,
    pub name: String,
}
impl Gpu {
    pub fn new(batch: usize, gamma: f32, rate: f32) -> Result<Self> {
        unsafe {
            let entry = Entry::load()?;
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default(), None)?;
            let selection = instance
                .enumerate_physical_devices()?
                .into_iter()
                .find_map(|p| {
                    let props = instance.get_physical_device_properties(p);
                    if props.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU {
                        return None;
                    }
                    let q = instance
                        .get_physical_device_queue_family_properties(p)
                        .iter()
                        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))?;
                    Some((
                        p,
                        q as u32,
                        CStr::from_ptr(props.device_name.as_ptr())
                            .to_string_lossy()
                            .into_owned(),
                    ))
                });
            let Some((physical, q, name)) = selection else {
                instance.destroy_instance(None);
                return Err("no physical integrated Vulkan compute adapter".into());
            };
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(q)
                .queue_priorities(&[0.5])];
            let device = match instance.create_device(
                physical,
                &vk::DeviceCreateInfo::default().queue_create_infos(&qci),
                None,
            ) {
                Ok(d) => d,
                Err(e) => {
                    instance.destroy_instance(None);
                    return Err(e.into());
                }
            };
            let queue = device.get_device_queue(q, 0);
            let len = N * 3 + batch * (95 + 780) + 1;
            let mut gpu = Self {
                _entry: entry,
                instance,
                device,
                queue,
                mem: Default::default(),
                buf: Default::default(),
                layout: Default::default(),
                pool: Default::default(),
                pipe_layout: Default::default(),
                pipe: Default::default(),
                cmd_pool: Default::default(),
                cmd: Default::default(),
                fence: Default::default(),
                mapped: None,
                len,
                batch,
                name,
            };
            let d = &gpu.device;
            gpu.buf = d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size((len * 4) as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?;
            let req = d.get_buffer_memory_requirements(gpu.buf);
            let props = gpu.instance.get_physical_device_memory_properties(physical);
            let index = props.memory_types[..props.memory_type_count as usize]
                .iter()
                .enumerate()
                .position(|(i, t)| {
                    req.memory_type_bits & (1 << i) != 0
                        && t.property_flags.contains(
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                })
                .ok_or("no coherent shared memory")?;
            gpu.mem = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index as u32),
                None,
            )?;
            d.bind_buffer_memory(gpu.buf, gpu.mem, 0)?;
            gpu.mapped = NonNull::new(
                d.map_memory(gpu.mem, 0, req.size, vk::MemoryMapFlags::empty())?
                    .cast(),
            );
            let bind = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            gpu.layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bind),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
            }];
            gpu.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let layouts = [gpu.layout];
            let set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(gpu.pool)
                    .set_layouts(&layouts),
            )?[0];
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(gpu.buf)
                .range((len * 4) as u64)];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)],
                &[],
            );
            let ranges = [vk::PushConstantRange::default()
                .size(16)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            gpu.pipe_layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let code = ash::util::read_spv(&mut std::io::Cursor::new(include_bytes!("ddqn.spv")))?;
            let module =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let result = d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(gpu.pipe_layout)],
                None,
            );
            d.destroy_shader_module(module, None);
            gpu.pipe = result.map_err(|(_, e)| e)?[0];
            gpu.cmd_pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(q),
                None,
            )?;
            gpu.cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(gpu.cmd_pool)
                    .command_buffer_count(1),
            )?[0];
            gpu.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmd = gpu.cmd;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, gpu.pipe);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                gpu.pipe_layout,
                0,
                &[set],
                &[],
            );
            for (i, count) in [
                batch * 3 * 128,
                batch * 3 * 64,
                batch * 3 * 3,
                batch * 64,
                batch * 128,
                N,
                64,
                N,
            ]
            .into_iter()
            .enumerate()
            {
                let mut constants = [0; 16];
                for (dst, value) in constants.as_chunks_mut::<4>().0.iter_mut().zip([
                    i as u32,
                    batch as u32,
                    gamma.to_bits(),
                    rate.to_bits(),
                ]) {
                    dst.copy_from_slice(&value.to_ne_bytes())
                }
                d.cmd_push_constants(
                    cmd,
                    gpu.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &constants,
                );
                d.cmd_dispatch(cmd, count.div_ceil(64) as u32, 1, 1);
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                )
            }
            d.end_command_buffer(cmd)?;
            Ok(gpu)
        }
    }
    pub fn optimize(
        &mut self,
        net: &mut Learner,
        replay: &[Transition],
        seed: &mut Seed,
    ) -> Result<f32> {
        unsafe {
            let ptr = self.mapped.ok_or("memory unmapped")?.as_ptr();
            {
                let data = std::slice::from_raw_parts_mut(ptr, self.len);
                data[..N].copy_from_slice(&net.online.weights);
                data[N..2 * N].copy_from_slice(&net.target.weights);
                for s in 0..self.batch {
                    let t = &replay[(seed.draw() % replay.len() as u64) as usize];
                    let x = 2 * N + s * 95;
                    data[x..x + 46].copy_from_slice(&t.x);
                    data[x + 46..x + 92].copy_from_slice(&t.next);
                    data[x + 92] = t.action as u8 as f32;
                    data[x + 93] = t.reward;
                    data[x + 94] = if t.terminal { 0. } else { 1. };
                }
            }
            let commands = [self.cmd];
            self.device.reset_fences(&[self.fence])?;
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&commands)],
                self.fence,
            )?;
            self.device
                .wait_for_fences(&[self.fence], true, 10_000_000_000)?;
            let data = std::slice::from_raw_parts(ptr, self.len);
            if !data[..N].iter().all(|x| x.is_finite()) {
                return Err("nonfinite GPU weights".into());
            }
            net.online.weights.copy_from_slice(&data[..N]);
            net.updates += 1;
            if net.updates.is_multiple_of(100) {
                net.target = net.online.clone()
            }
            Ok((0..self.batch)
                .map(|s| data[2 * N + self.batch * 95 + s * 780 + 778])
                .sum::<f32>()
                / self.batch as f32)
        }
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            if self.mapped.is_some() {
                d.unmap_memory(self.mem)
            }
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_pipeline(self.pipe, None);
            d.destroy_pipeline_layout(self.pipe_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.layout, None);
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
            d.destroy_device(None);
            self.instance.destroy_instance(None)
        }
    }
}
