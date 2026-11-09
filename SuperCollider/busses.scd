~targetAudioBus = Bus.audio(s);
~inputAudioBus = Bus.audio(s);
~phasorTests = ~num_strings.collect{Bus.control(s).set(1)};
~directions = ~num_strings.collect{Bus.control(s).set(1)};
~ampDiffs = ~num_strings.collect{Bus.control(s).set(0.1)};
~sineStates = ~num_strings.collect{Bus.control(s).set(0.1)};
~stringGain = ~num_strings.collect{Bus.control(s).set(1.0)};
~amp_mod_bus = ~num_strings.collect{Bus.control(s)};
~string_polarity = ~num_strings.collect{Bus.control(s).set(1)};
~trainingAudioSel = Bus.control(s);
~integration_factor = Bus.control(s).set(0.3);
~delayTimeBus = Bus.control(s);
~stringAmpControlBal = Bus.control(s);
~sine_amp_bus = Bus.control(s);
~trainingAudioPaths = nil; // Initialize as nil - will be populated by OSC message
~trainingAudioBuffers = nil;
~trainingAudio = nil;  // Current active buffer

//Monitoring
~strings_filter_monitor = Bus.audio(s, ~num_strings);
~strings_in_monitor = Bus.audio(s, ~num_strings);
~target_monitor = Bus.audio(s);