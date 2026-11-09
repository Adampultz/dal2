	// Define SynthDefs
	SynthDef(\trainingAudio, {
		|buf, outChanPy, outChanMonitor, analysisBus, inChanOffset, trainingAudioSel, outBlackhole, target_audio_input_chan, room_audio_input_chan, sine_amp_master_bus, schmitt_high = 0.07, schmitt_low = 0.03|
		var src, live_input, room_audio_input, target_volume, target_volume_integrated, target_vol_trig;

	live_input = HPF.ar(LeakDC.ar(SoundIn.ar(target_audio_input_chan)), 60);
		room_audio_input = SoundIn.ar(room_audio_input_chan);
		target_volume = RMS.kr(live_input, 4);
		target_volume_integrated = Integrator.kr(target_volume, 0.95).scope;
		target_vol_trig = OnePole.kr(Schmidt.kr(target_volume_integrated, schmitt_low, schmitt_high), 0.999).scope;
		live_input = XFade2.ar(room_audio_input, live_input, (target_vol_trig * 2) - 1);

		src = Select.ar(In.kr(trainingAudioSel).asInteger,
			[
				// Mode 0: Audio input
				live_input,

				// Mode 1: Buffer playback
				PlayBuf.ar(1, buf, loop: 1) * 0.5,

				// Mode 2: Harmonic sine spectrum
				Mix((~num_strings.collect{|i| SinOsc.ar(~sine_spectrum[i], 0,
					~sine_amp_array[i]) * AmpComp.kr(~sine_spectrum[i])}) / ~num_strings) * In.kr(sine_amp_master_bus),
			// Mode 3: sine mixture (odd harmonics)
			Mix((~num_strings.collect{|i| SinOsc.ar(~odd_sine_spectrum[i], 0,
				~sine_amp_array[i]) * AmpComp.kr(~odd_sine_spectrum[i])}) / ~num_strings) * In.kr(sine_amp_master_bus),

				// Mode 4: Random sine mixture

				Mix(~num_strings.collect{|i|
    var freq = ~minFreq.exprand(~maxfreq);
				// var amp = 0.1.rrand(1).ampdb.linlin(-65, 1.0, 0.0, 1.0);
				var amp = ~sine_amp_array[i];
    (SinOsc.ar(freq) * AmpComp.kr(freq) * amp) / ~num_strings * In.kr(sine_amp_master_bus);
})
			]
		);

		src = HPF.ar(src, 30);
		src = LPF.ar(src, 5000);

		Out.ar(outBlackhole, src);
	Out.ar(outChanMonitor, src);
	}).add;

	SynthDef(\ltdm_strings, {
		|filter_sel = 1, output_sel = 0, m_avg_samps = 32, lpf_freq = 8000, outChanMonitor, outBlackhole, in_chan|
	var src, filter, audio_out;
	src = ~num_strings.collect{|i| SoundIn.ar(i + in_chan)};
	src = LeakDC.ar(src);
	src = src = src * OnePole.kr(\string_polarity.kr(1 ! ~num_strings);
	);
	filter = Select.ar(filter_sel,
		[
			src,
			MovingAverage.ar(src, m_avg_samps),
			LPF.ar(src, lpf_freq)
	]);
	audio_out = Select.ar(output_sel,
		[
			filter[0], filter[1], Mix(filter) / ~num_strings]);

	Out.ar(outBlackhole, Mix(filter));
	Out.ar(~paOutChan, SplayAz.ar(~num_pa_speakers, filter));
	Out.ar(~strings_filter_monitor, filter);
	Out.ar(~strings_in_monitor, src);
		// Out.ar(~paOutChan, pan_array);
	}).add;

	SynthDef(\strings, {
		|freqBus, in_chan, outChanPy, outChanMonitor, analysisBus, stringGain, outChan, outBlackhole, delayTime, amp_mod_bus, amp_mod_balance_control, gate = 1.0, pa_out_chan|
		var oscArray, amp, ampDiffNeighbours, directions, sineAM, sineState, amp_mod_balance, sumSigs, sumSigsDelayed, sine_mod_array,amp_mod_array, pan_array, amp_deviation_squared, amp_variance = 0, standard_deviation = 0, mean_amps = 0, env, polarity;

	polarity = \string_polarity.kr(1 ! ~num_strings);
		sine_mod_array = ~num_strings.collect{};
		amp_mod_array = ~num_strings.collect{};

		env = EnvGen.kr(Env.asr(3, 1, 10), gate, doneAction: 2);

		// Input from 8 self-oscillating strings
	oscArray = ~num_strings.collect{|i| SoundIn.ar(in_chan + i)} * env;
		// oscArray = oscArray * In.kr(stringGain);

		// Get amplitude of each string
		amp = RMS.ar(oscArray, 20).ampdb.linlin(-75.0, 0.0, 0, 1.0);
		amp = Integrator.ar(amp, In.kr(~integration_factor));

		mean_amps = amp.mean;

		amp_deviation_squared = ~num_strings.collect{|i|
			(amp[i] - mean_amps).squared;
		};

		amp_variance = amp_deviation_squared.mean;

		standard_deviation = amp_variance.sqrt;

		// Calculate amplitude difference between string and neighbors
		ampDiffNeighbours = ~num_strings.collect{|i|
			var meanNeighbours, prevN, nextN;
			prevN = amp[(i - 1) % ~num_strings];
			nextN = amp[(i + 1) % ~num_strings];
			meanNeighbours = [prevN, nextN].mean;
			meanNeighbours - amp[i];
		};

		// Read direction values from control buses
		directions = ~num_strings.collect{|i| In.kr(~directions[i])};

		// Create sine AM oscillators
		sineAM = SinOsc.ar(directions, 0, 0.5, 0.5);
		sineState = sineAM > 0.5;

		// Output to control buses
		~num_strings.do{|i|
			Out.kr(~phasorTests[i], Slope.ar(sineAM[i]));
			Out.kr(~ampDiffs[i], ampDiffNeighbours[i]);
			Out.kr(~sineStates[i], sineState[i])
		};

		~num_strings.do{|i|
		var string_idx = oscArray[i] * OnePole.kr(polarity[i], 0.9);
			sine_mod_array[i] = string_idx * sineAM[i];
			amp_mod_array[i] = string_idx * OnePole.kr(In.kr(~amp_mod_bus[i]));
		};

		amp_mod_balance = XFade2.ar(sine_mod_array, amp_mod_array, In.kr(amp_mod_balance_control));

		// sumSigs = Mix(LeakDC.ar(oscArray * sineAM)) * 2.0;
		sumSigs = Mix(LeakDC.ar(amp_mod_balance)) * 3.0;
		sumSigsDelayed = DelayN.ar(sumSigs, delaytime: In.kr(delayTime));

		// Pan each string according to its squared deviation from the mean
	pan_array = PanAz.ar(~num_pa_speakers, oscArray, LFSaw.ar(amp_deviation_squared, ~num_strings.collect{|i| i * 2 / ~num_strings})).sum;



		// Output mixed signal
		Out.ar(outChan, [sumSigs, sumSigsDelayed]);
		Out.ar(outBlackhole, Mix(oscArray));
		// Out.ar(~paOutChan, SplayAz.ar(4, oscArray));
	Out.ar(pa_out_chan, pan_array);
	}).add;

	SynthDef(\monitor, {|mon_mode = 0, string_sel = 1, strings_in_bus, strings_filter_bus, target_bus, mon_channel|
		var strings_in, strings_out, target_audio, strings_mixdown, monitor_mix;
		strings_in = Mix(In.ar(strings_in_bus, ~num_strings));
	strings_out = Mix(In.ar(strings_filter_bus, ~num_strings)); // The filtered output
		target_audio = In.ar(target_bus); // Target audio
		strings_mixdown = Select.ar(string_sel, [strings_in, strings_out]);
	monitor_mix = Select.ar(mon_mode, [strings_mixdown.dup(2), target_audio.dup(2), [strings_mixdown, target_audio]]);
		Out.ar(mon_channel + ~channel_offset, monitor_mix);
	}).add;