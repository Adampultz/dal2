use crate::config::AudioConfig;
use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{BufferSize, Device, Host, SampleFormat, StreamConfig};

/// The output device and stream settings for real-time playback.
/// (An input device for live audio / the string pickup can be added here later.)
pub struct AudioDeviceConfig {
    pub output_device: Device,
    pub output_stream_config: StreamConfig,
    pub num_output_channels: usize,
}

impl AudioDeviceConfig {
    pub fn new(host: &Host, audio_config: &AudioConfig) -> Result<Self> {
        list_output_devices(host);

        let output_device = match audio_config.output_device_idx {
            Some(idx) => host
                .output_devices()?
                .nth(idx)
                .ok_or_else(|| anyhow!("no output device with index {idx}"))?,
            None => host
                .default_output_device()
                .ok_or_else(|| anyhow!("no default output device"))?,
        };

        // The callback writes f32 samples, so look for an f32 config with at least two
        // channels (target left, instrument right) that supports the configured sample rate
        let sample_rate = audio_config.sample_rate as u32;
        let supported = output_device
            .supported_output_configs()
            .context("error getting output configs")?
            .find(|c| {
                c.sample_format() == SampleFormat::F32
                    && c.channels() >= 2
                    && c.min_sample_rate() <= sample_rate
                    && c.max_sample_rate() >= sample_rate
            })
            .ok_or_else(|| anyhow!("output device has no f32 stereo config at {sample_rate} Hz"))?
            .with_sample_rate(sample_rate);

        let mut output_stream_config: StreamConfig = supported.config();
        if let Some(frames) = audio_config.buffer_size {
            output_stream_config.buffer_size = BufferSize::Fixed(frames);
        }
        let num_output_channels = output_stream_config.channels as usize;

        if let Ok(description) = output_device.description() {
            println!("Using output device: {} ({} channels, {} Hz)",
                description.name(), num_output_channels, sample_rate);
        }

        Ok(Self {
            output_device,
            output_stream_config,
            num_output_channels,
        })
    }
}

fn list_output_devices(host: &Host) {
    println!("Output devices:");
    let Ok(devices) = host.output_devices() else {
        return;
    };
    for (i, device) in devices.enumerate() {
        let Ok(description) = device.description() else {
            continue;
        };
        println!("  [{}] {}", i, description.name());
    }
}
