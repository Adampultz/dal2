use crate::audio_device_config::{AudioDeviceConfig, AudioInputDeviceConfig};
use crate::synth::{AudioFrame, FIRST_STRING_SLOT, INSTRUMENT_SLOT, MAX_OSCILLATORS, TARGET_SLOT};
use anyhow::Result;
use cpal::traits::{DeviceTrait, StreamTrait};

/// Real-time playback only: plays the two mixes of each `AudioFrame` on the output
/// device (target left, instrument right) and records every whole frame unscaled into
/// a lock-free FIFO, which the environment reads for the analysis.
/// Knows nothing about oscillators: the sound source is passed in as a closure.
pub struct AudioStream {
    device_config: AudioDeviceConfig,
    recorder: rtrb::Producer<AudioFrame>,
    output_gain: f32,
}

impl AudioStream {
    pub fn new(device_config: AudioDeviceConfig, recorder: rtrb::Producer<AudioFrame>, output_gain: f32) -> Self {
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
        F: FnMut() -> AudioFrame + Send + 'static,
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
                frame[0] = (sample[TARGET_SLOT] * output_gain).clamp(-1.0, 1.0);
                if frame.len() > 1 {
                    frame[1] = (sample[INSTRUMENT_SLOT] * output_gain).clamp(-1.0, 1.0);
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

/// Real strings: records one pickup per string from the input device into the same kind of
/// frame as the sines, with the instrument mix as the sum of the pickups. With a live target,
/// its channel is recorded in the same frames, so target and strings are always heard together.
/// The returned `Stream` must be kept alive: dropping it stops the recording.
pub fn start_string_input(
    device_config: AudioInputDeviceConfig,
    first_channel: usize,
    num_strings: usize,
    target_channel: Option<usize>,
    mut recorder: rtrb::Producer<AudioFrame>,
) -> Result<cpal::Stream> {
    let num_channels = device_config.num_input_channels;
    let input_data_fn = move |data: &[f32], _: &cpal::InputCallbackInfo| {
        for channels in data.chunks_exact(num_channels) {
            let mut frame: AudioFrame = [0.0; FIRST_STRING_SLOT + MAX_OSCILLATORS];
            let pickups = &channels[first_channel..first_channel + num_strings];
            frame[FIRST_STRING_SLOT..FIRST_STRING_SLOT + num_strings].copy_from_slice(pickups);
            frame[INSTRUMENT_SLOT] = pickups.iter().sum();
            if let Some(channel) = target_channel {
                frame[TARGET_SLOT] = channels[channel];
            }
            // If the FIFO is full the frame is dropped: it's emptied before every analysis
            let _ = recorder.push(frame);
        }
    };
    let stream = device_config.input_device.build_input_stream(
        device_config.input_stream_config,
        input_data_fn,
        err_fn,
        None,
    )?;
    stream.play()?;
    Ok(stream)
}

fn err_fn(err: cpal::Error) {
    eprintln!("an error occurred on the audio stream: {err}");
}
