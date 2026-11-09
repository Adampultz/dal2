use crate::config::AudioConfig;
use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{BufferSize, Device, Host, SampleFormat, StreamConfig};

/// The output device and stream settings for real-time playback.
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

/// The input device and stream settings for the string pickups. Kept separate from
/// `AudioDeviceConfig` so that running the sine oscillators needs no input device.
pub struct AudioInputDeviceConfig {
    pub input_device: Device,
    pub input_stream_config: StreamConfig,
    pub num_input_channels: usize,
}

impl AudioInputDeviceConfig {
    /// `channels_needed` is how many channels the device must have to reach every one that's read.
    pub fn new(host: &Host, audio_config: &AudioConfig, channels_needed: usize) -> Result<Self> {
        list_input_devices(host);

        let input_device = match (&audio_config.input_device_name, audio_config.input_device_idx) {
            (Some(name), _) => host
                .input_devices()?
                .find(|device| device.description().is_ok_and(|description| description.name() == name))
                .ok_or_else(|| anyhow!("no input device called {name}"))?,
            (None, Some(idx)) => host
                .input_devices()?
                .nth(idx)
                .ok_or_else(|| anyhow!("no input device with index {idx}"))?,
            (None, None) => host
                .default_input_device()
                .ok_or_else(|| anyhow!("no default input device"))?,
        };

        // The callback reads f32 samples, so look for an f32 config at the configured sample
        // rate with enough channels to reach the last one that's read
        let sample_rate = audio_config.sample_rate as u32;
        let supported = input_device
            .supported_input_configs()
            .context("error getting input configs")?
            .find(|c| {
                c.sample_format() == SampleFormat::F32
                    && c.channels() as usize >= channels_needed
                    && c.min_sample_rate() <= sample_rate
                    && c.max_sample_rate() >= sample_rate
            })
            .ok_or_else(|| anyhow!(
                "input device has no f32 config with {channels_needed} channels at {sample_rate} Hz \
                 (check string_input_offset and target_input_channel)"
            ))?
            .with_sample_rate(sample_rate);

        let mut input_stream_config: StreamConfig = supported.config();
        if let Some(frames) = audio_config.buffer_size {
            input_stream_config.buffer_size = BufferSize::Fixed(frames);
        }
        let num_input_channels = input_stream_config.channels as usize;

        if let Ok(description) = input_device.description() {
            println!("Using input device: {} ({} channels, {} Hz)",
                description.name(), num_input_channels, sample_rate);
        }

        Ok(Self {
            input_device,
            input_stream_config,
            num_input_channels,
        })
    }
}

fn list_input_devices(host: &Host) {
    println!("Input devices:");
    let Ok(devices) = host.input_devices() else {
        return;
    };
    for (i, device) in devices.enumerate() {
        let Ok(description) = device.description() else {
            continue;
        };
        println!("  [{}] {}", i, description.name());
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
