var createOSCHandler;

// OSCdef to load training audio from a folder path
OSCdef(\loadTrainingAudioPath, {|msg, time, addr, recvPort|
	var audioPath = msg[1].asString;
	var rotationCount = msg[2].asInteger;  // Get rotation count from Python
	var pathObj = PathName(audioPath);
	var audioFiles;
	var startIndex;

	"=== Loading Training Audio ===".postln;
	("Folder path: " ++ audioPath).postln;
	("Rotation count: " ++ rotationCount).postln;

	// Get all audio files from the folder (wav, aiff, aif)
	audioFiles = pathObj.files.select({ |file|
		var ext = file.extension.toLower;
		(ext == "wav") || (ext == "aiff") || (ext == "aif")
	});

	if (audioFiles.size == 0, {
		"ERROR: No audio files found in folder!".postln;
		~pythonOSCAddress.sendMsg("/training_audio_loaded", 0, 0, "No audio files found");
	}, {
		("Found " ++ audioFiles.size ++ " audio files").postln;

		// Calculate starting index using modulo
		startIndex = rotationCount % audioFiles.size;
		("Calculated starting index: " ++ startIndex).postln;

		// Store the paths
		~trainingAudioPaths = audioFiles;

		// Allocate array for buffers
		~trainingAudioBuffers = Array.newClear(audioFiles.size);

		// Load all buffers
		audioFiles.do({ |file, i|
			("Loading [" ++ (i+1) ++ "/" ++ audioFiles.size ++ "]: " ++ file.fileName).postln;

			~trainingAudioBuffers[i] = Buffer.read(s, file.fullPath, action: { |buf|
				if (buf.notNil, {
					buf.normalize;
					("✓ Loaded: " ++ file.fileName).postln;
				}, {
					("ERROR loading: " ++ file.fileName).postln;
				});
			});
		});

		// Wait for all buffers to load, then set the CORRECT starting buffer
		fork {
			s.sync;  // Wait for all buffer operations to complete

			// Set the starting index from Python's calculation
			~currentTrainingAudioIndex = startIndex;
			~trainingAudio = ~trainingAudioBuffers[startIndex];

			"=== All Training Audio Loaded Successfully ===".postln;
			("Total buffers: " ++ ~trainingAudioBuffers.size).postln;
			("Active buffer: #" ++ (startIndex + 1) ++ " - " ++ ~trainingAudioPaths[startIndex].fileName).postln;

			// Send confirmation to Python WITH the starting index
			~pythonOSCAddress.sendMsg("/training_audio_loaded", ~trainingAudioBuffers.size, startIndex, "success");
		};
	});
}, '/load_training_audio_path');

// OSCdef to switch between pre-loaded buffers
OSCdef(\switchTrainingAudio, {|msg, time, addr, recvPort|
	var newIndex = msg[1].asInteger;

	if (~trainingAudioBuffers.isNil, {
		"ERROR: No training audio buffers loaded yet!".postln;
		~pythonOSCAddress.sendMsg("/training_audio_switched", newIndex, 0, "No buffers loaded");
	}, {
		if ((newIndex >= 0) && (newIndex < ~trainingAudioBuffers.size), {
			~currentTrainingAudioIndex = newIndex;
			~trainingAudio = ~trainingAudioBuffers[newIndex];

			("Switched to buffer [" ++ (newIndex + 1) ++ "/" ++ ~trainingAudioBuffers.size ++ "]: " ++ ~trainingAudioPaths[newIndex].fileName).postln;

			// Update the running synth if it exists
			if (~trainingSynth.notNil, {
				~trainingSynth.set(\buf, ~trainingAudio);
				"Updated synth with new buffer".postln;
			});

			// Send confirmation back to Python
			~pythonOSCAddress.sendMsg("/training_audio_switched", newIndex, 1, "success");
		}, {
			("ERROR: Invalid buffer index " ++ newIndex ++ " (must be 0-" ++ (~trainingAudioBuffers.size - 1) ++ ")").postln;
			~pythonOSCAddress.sendMsg("/training_audio_switched", newIndex, 0, "Invalid index");
		});
	});
}, '/switch_training_audio');

// OSCdef to query the number of loaded buffers
OSCdef(\getNumTrainingAudios, {|msg, time, addr, recvPort|
	var numBuffers = if (~trainingAudioBuffers.notNil, { ~trainingAudioBuffers.size }, { 0 });
	~pythonOSCAddress.sendMsg("/num_training_audios", numBuffers);
	("Sent buffer count to Python: " ++ numBuffers).postln;
}, '/get_num_training_audios');

// OSCdef for resetting oscillators
OSCdef(\resetOscillators, {|msg, time, addr, recvPort|
	~oscFreqs = ~num_strings.collect{exprand(~minFreq, ~maxfreq)}.sort;
	~oscFreqs.do({ |freq, i|
		~oscFreqBusses[i].set(freq);
	});
	"Oscillators reset with new random frequencies".postln;
}, '/reset_oscillators');

// Start/stop handler
createOSCHandler = {|name, key, port|
	var running = false;
	OSCdef(name,
		{ |msg, time, addr, recvPort|
			msg.postln;

			if (msg[1] == true, {
				if (running == false, {
					{
						~initiate.value;
						s.sync;
						running = true;
					}.fork;
				})
			});

			if (msg[1] == false, {
				if (running == true, {
					"SuperCollider shutting down synths".postln;
					{
						if (~trainingSynth.notNil, { ~trainingSynth.free });
						if (~stringSynth.notNil, { ~stringSynth.set(\gate, 0)});
						if (~updateTask.notNil, { ~updateTask.stop });
						s.sync;
						running = false;
					}.fork;
				})
			})
		},
		key, nil, port
	).permanent_(true);
};

createOSCHandler.(\loss_osc, '/osc_from_python', 2222);

