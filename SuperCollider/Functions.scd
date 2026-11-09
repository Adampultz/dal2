	// Define string direction update function
	~updateDirection = {
		~num_strings.do{|i|
			var phasorTestVal, ampDiffs, phasorDir, sineStates, sendVal;

			phasorTestVal = ~phasorTests[i].getSynchronous.sign;
			ampDiffs = ~ampDiffs[i].getSynchronous;
			sineStates = ~sineStates[i].getSynchronous;

			if (phasorTestVal == 0, { phasorTestVal = 1 });
			if (~freqStates[i] == 0, { ~freqStates[i] = 1 });

			phasorDir = (phasorTestVal * 2) - 1;
			sendVal = phasorTestVal * ampDiffs * ~freqStates[i];
			~freqStates[i] = sendVal.sign.asInteger;

			~directions[i].set(sendVal);
		};
	};

OSCdef(\osc_speculative, {|msg, time, addr, recvPort|
	msg.postln;
	~set_button.(msg[1]).defer;
	\unmatching.postln}, '/adam', nil);

~makeClock = {
	var start_time;

	{|trigger|
		var time;
		time = Date.getDate.rawSeconds.asInteger;

		if (trigger == 1) {
			start_time = time;
		};
		if (trigger == 0) {
			var raw_secs = time - start_time;
			var mins = raw_secs div: 60;          // integer division, no Float
			var secs = raw_secs % 60;
			var str = "%:%".format(
				mins.asString.padLeft(2, "0"),
				secs.asString.padLeft(2, "0")
			);
			str                                   // explicit return value
		}
	}
};


