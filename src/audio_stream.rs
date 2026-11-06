use crate::audio_device_config::AudioDeviceConfig;
use anyhow::Result;
use cpal::traits::{DeviceTrait, StreamTrait};

/// Real-time playback only: plays `[target, instrument]` frames on the output
/// device (target left, instrument right) and records every frame unscaled into
/// a lock-free FIFO, which the environment reads for the analysis.
/// Knows nothing about oscillators: the sound source is passed in as a closure.
pub struct AudioStream {
    device_config: AudioDeviceConfig,
    recorder: rtrb::Producer<[f32; 2]>,
    output_gain: f32,
}

impl AudioStream {
    pub fn new(device_config: AudioDeviceConfig, recorder: rtrb::Producer<[f32; 2]>, output_gain: f32) -> Self {
        Self {
            device_config,
            recorder,
            output_gain,
        }
    }

    /// Builds and starts the output stream. The returned `Stream` must be kept
    /// alive: dropping it stops the audio.
    pub fn start<F>(self, mut source: F) -> Result<cpal::Stream>
    where
        F: FnMut() -> [f32; 2] + Send + 'static,
    {
        let AudioStream {
            device_config,
            mut recorder,
            output_gain,
        } = self;
        let num_channels = device_config.num_output_channels;

        let output_data_fn = move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            for frame in data.chunks_mut(num_channels) {
                let sample = source();
                // Analysis gets the raw signal; if the FIFO is full the frame is dropped
                let _ = recorder.push(sample);
                frame[0] = (sample[0] * output_gain).clamp(-1.0, 1.0);
                if frame.len() > 1 {
                    frame[1] = (sample[1] * output_gain).clamp(-1.0, 1.0);
                }
                for extra in frame.iter_mut().skip(2) {
                    *extra = 0.0;
                }
            }
        };

        let stream = device_config.output_device.build_output_stream(
            device_config.output_stream_config,
            output_data_fn,
            err_fn,
            None,
        )?;
        stream.play()?;
        Ok(stream)
    }
}

fn err_fn(err: cpal::Error) {
    eprintln!("an error occurred on the audio stream: {err}");
}
