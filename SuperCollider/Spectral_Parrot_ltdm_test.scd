(
var numChannels = 20;
var sampleRate = 48000;

s.options.memSize_(2.pow(20));
// s.options.sampleRate_(sampleRate);
s.options.numInputBusChannels_(50);
// s.options.hardwareBufferSize_(256);
s.options.numOutputBusChannels_(30);
s.options.recChannels_(8);
s.options.maxSynthDefs = 2048;
s.options.maxNodes = 2048;
s.recHeaderFormat = "wav";

s.options.outDevice_("Blackhole16_FirefaceUFXIII");
s.options.inDevice_("Blackhole16_FirefaceUFXIII");

/*s.options.outDevice_("Blackhole16_Scarlett18i20");
s.options.inDevice_("Blackhole16_Scarlett18i20");*/
/*,
s.options.outDevice_("Blackhole16_FirefaceUCX");
s.options.inDevice_("Blackhole16_FirefaceUCX");*/


~num_strings = 8;
~num_pa_speakers = 4;
~string_source = 0; // 0 = Ferromagnetic, 1 = ltdm

~minFreq = 50;
~maxfreq = 1000;
~delayTime = 0.001; // to compensate for phase differences between the two speakers
~training_audio_sel_val = 0; // 0 = Audio input, 1 = Sample, 2 = harmonic sine spectrums, 3 = odd harmonics, 4 = Summed sines (random

~harmonics = [1, 3, 5, 7, 9, 11, 13, 15];
~sine_spectrum = ~num_strings.collect{|i| ~minFreq * (i + 1)};
~odd_sine_spectrum = ~num_strings.collect{|i| ~minFreq * ~harmonics[i]};
~sine_amp_array = [1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.025, 0.0125].sqrt;
// ~sine_amp_array = 8.collect{1};
~sine_amp_master = 0.5;

~channel_offset = 16;
~monitor_channel = 8;
// ~target_audio_channel = 9  + ~channel_offset; // Currently bass pickup
~target_audio_channel = 10 + ~channel_offset; // Currently bass pickup
// ~room_audio_channel = 10 + ~channel_offset; // Room microphone
~room_audio_channel = 9 + ~channel_offset; // Room microphone
~string_in_chan = 0 + ~channel_offset;
~parrotOutChan = ~num_pa_speakers + ~channel_offset;
~paOutChan = 0 + ~channel_offset;
~trainingOutChan = ~channel_offset;
~outBlackholeTraining = 0;
~outBlackholeStrings = 1;
~currentTrainingAudioIndex = 0;
~oscFreqs = ~num_strings.collect{exprand(~minFreq, ~maxfreq)}.sort;
~freqStates = ~num_strings.collect{1};

~pythonOSCAddress = NetAddr("127.0.0.1", 3333);

~initiate = {
	/*	// Make sure we have loaded audio before starting
	if (~trainingAudio.isNil, {
	"ERROR: No training audio loaded! Send /load_training_audio_path first.".postln;
	}, {*/
	if (~monitor_synth.notNil) { ~monitor_synth.free };
if (~stringSynth.notNil) { ~stringSynth.free };
		if (~trainingSynth.notNil) { ~trainingSynth.free };
	if (~updateTask.notNil) { ~updateTask.stop };
	~trainingSynth = Synth(\trainingAudio, [
		\buf, ~trainingAudio,  // Use ~trainingAudio directly (current buffer)
		\analysisBus, ~targetAudioBus,
		\trainingAudioSel, ~trainingAudioSel,
		\target_audio_input_chan, ~target_audio_channel,
		\room_audio_input_chan, ~room_audio_channel,
		\sine_amp_master_bus, ~sine_amp_bus,
		\outChanMonitor, ~target_monitor,
		\outBlackhole, ~outBlackholeTraining
	], target: ~audioGrp);

	~monitor_synth = Synth(\monitor, [
		\strings_in_bus, ~strings_in_monitor,
		\strings_filter_bus, ~strings_filter_monitor,
		\target_bus, ~target_monitor,
		\mon_channel, ~monitor_channel,
	], target: ~analysisGrp);

	switch(~string_source)
	{0} {
	~stringSynth = Synth(\strings, [
		\analysisBus, ~inputAudioBus,
		\stringGain, ~stringGain,
		\outChan, ~parrotOutChan,
		\outBlackhole, ~outBlackholeStrings,
		\delayTime, ~delayTimeBus,
		\amp_mod_bus, ~amp_mod_bus,
		\in_chan, ~string_in_chan,
		\pa_out_chan, ~paOutChan,
		\amp_mod_balance_control, ~stringAmpControlBal,

	], target: ~audioGrp);
	}
	{1} {
		~stringSynth = Synth(\ltdm_strings, [
		\outBlackhole, ~outBlackholeStrings,
		\in_chan, ~string_in_chan,
		\m_avg_samps, 32,
	], target: ~audioGrp);
	};

	~updateTask = Task({
		loop {
			~updateDirection.value;
			0.02.wait;
		}
	}).play;

	/*		"Training synths started successfully".postln;
	});*/
};

"osc.scd".loadRelative;

s.waitForBoot({
	"busses.scd".loadRelative;

	~num_strings.do{|i|

		~phasorTests[i].set(1);
		~directions[i].set(1);
		~ampDiffs[i].set(0.1);
		~amp_mod_bus[i].set(1.0);
		~sineStates[i].set(0.1);
		~stringGain[i].set(1.5);
	};
	~trainingAudioSel.set(~training_audio_sel_val);
	~integration_factor.set(0.3);
	~stringAmpControlBal.set(-1);
	~sine_amp_bus.set(~sine_amp_master);

	// Set string gains
	~stringGain.do{|i| i.set(1.5)};
	~delayTimeBus.set(~delayTime);

	s.sync;

	"SuperCollider booted - waiting for training audio path from Python...".postln;

	// Create audio groups
	~audioGrp = Group.new;
	~analysisGrp = Group.new(~audioGrp, \addAfter);

	s.sync;

	"Functions.scd".loadRelative;

	"speculative_osc.scd".loadRelative;

	s.sync;

	"SynthDefs.scd".loadRelative;

	s.sync;

	"SuperCollider ready! Send /load_training_audio_path to begin.".postln;
});
);

s.plotTree