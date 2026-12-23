//! Keeps compiled shaders from one launch to the next.
//!
//! A phone's Vulkan driver compiles a pipeline each time the app creates it and keeps nothing by
//! itself, which is a third of a second for the renderer's own on every start. What it hands out
//! through [`wgpu::PipelineCache`] is written to the app's cache folder instead and read back
//! before the first pipeline is made. The driver checks that it was made by the same driver for
//! the same GPU, and compiles afresh when it was not, as after a system update.

use std::{path::PathBuf, sync::Arc};

/// The compiled shaders of one device.
pub(crate) struct PipelineStore {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    /// How much was read back, to tell whether anything was compiled since.
    held: usize,
}

impl PipelineStore {
    /// Reads back what an earlier launch kept. `None` where the driver keeps compiled shaders by
    /// itself or cannot hand them out.
    pub(crate) fn open(device: &wgpu::Device, adapter: &wgpu::AdapterInfo) -> Option<Arc<Self>> {
        match cfg!(target_os = "android") {
            true => Self::open_in(
                PathBuf::from(std::env::var_os("XDG_CACHE_HOME")?),
                device,
                adapter,
            ),
            false => None,
        }
    }

    fn open_in(
        folder: PathBuf,
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
    ) -> Option<Arc<Self>> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let path = folder.join(wgpu::util::pipeline_cache_key(adapter)?);
        let data = std::fs::read(&path).ok();
        // SAFETY: the file was written by `save`, whole or not at all, from what this same call
        // hands out. wgpu checks that it belongs to this device and driver, and starts empty
        // when it does not.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("pipelines"),
                data: data.as_deref(),
                fallback: true,
            })
        };
        Some(Arc::new(Self {
            cache,
            path,
            held: data.map_or(0, |data| data.len()),
        }))
    }

    pub(crate) fn cache(&self) -> &wgpu::PipelineCache {
        &self.cache
    }

    /// Writes the compiled shaders out when there are more than were read back. It takes a few
    /// milliseconds, so call it away from the thread that draws.
    pub(crate) fn save(&self) {
        let Some(data) = self.cache.get_data() else {
            return;
        };
        if data.len() <= self.held {
            return;
        }
        // Put in place at once, so a process that dies meanwhile leaves the old file or the new.
        let partial = self.path.with_extension("part");
        let written = self
            .path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&partial, &data))
            .and_then(|()| std::fs::rename(&partial, &self.path));
        if let Err(error) = written {
            log::warn!("cannot keep the compiled shaders: {error}");
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn what_one_launch_compiles_the_next_reads_back() -> anyhow::Result<()> {
        let instance = crate::WgpuContext::instance(None);
        let adapter =
            gpui::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        if !adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return Ok(());
        }
        let (device, _queue) = gpui::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::PIPELINE_CACHE,
            ..Default::default()
        }))?;
        let folder = std::env::temp_dir().join(format!("gpui-pipelines-{}", std::process::id()));
        let open = || {
            PipelineStore::open_in(folder.clone(), &device, &adapter.get_info())
                .expect("the device has the feature")
        };
        let compile = |store: &PipelineStore| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: Some(store.cache()),
            })
        };

        let first = open();
        assert_eq!(first.held, 0);
        compile(&first);
        first.save();
        let second = open();
        assert!(
            second.held > 0,
            "the second launch finds what the first compiled"
        );
        compile(&second);
        let kept = std::fs::metadata(&second.path)?.modified()?;
        second.save();
        assert_eq!(
            std::fs::metadata(&second.path)?.modified()?,
            kept,
            "nothing was new"
        );

        // A file that is not the driver's own is left out, not trusted.
        std::fs::write(&second.path, b"not compiled shaders")?;
        compile(&open());
        std::fs::remove_dir_all(&folder)?;
        Ok(())
    }
}
