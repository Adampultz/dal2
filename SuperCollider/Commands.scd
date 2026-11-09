~initiate.value

~delayTimeBus.set(0.002);

s.plotTree;

~monitor_synth.set(\mon_channel, 8);
~monitor_synth.set(\mon_mode, 0);
~monitor_synth.set(\mon_mode, 1);
~monitor_synth.set(\mon_mode, 2);
~monitor_synth.set(\string_sel, 1);

~trainingAudioSel.set(4);au

~stringSynth.set(\m_avg_samps, 32);
~sine_amp_bus.set(0.5);

~trainingAudioSel.set()
~monitor_synth.free;
s.plotTree;

~string_polarity[0].set(1);
~string_polarity[1].set(1);
~string_polarity[2].set(1);
~string_polarity[3].set(1);
~string_polarity[4].set(1);
~string_polarity[5].set(1);
~string_polarity[6].set(1);
~string_polarity[7].set(1);
~string_polarity[8].set(1);

~trainingSynth.set(\schmitt_high, 0.07)
~trainingSynth.set(\schmitt_low, 0.03)

~trainingAudioSel.set(4);

/adam
OSCdef(\osc_speculative, {|msg, time, addr, recvPort|
	~set_button(msg[1]).defer;
	\unmatching.postln}, '/adam', nil);

(
var w = Window.new("Osc listener", Rect(128, 64, 700, 700)).alwaysOnTop_(true);
var b = Button(w, Rect(128, 64, 300, 300));
b.states_([["Off", Color.white, Color.red], ["On", Color.white, Color.green]])
.action_({ arg butt;
            butt.value.postln;
        });
~set_button = {|val = 0|
	val.postln;
	b.valueAction = val.asInteger};
w.front;
)



~set_button.(1)



(
w = Window.new("Example");

b = Button(w, Rect(90, 20, 200, 30))
        .states_([
            ["sine", Color.black, Color.rand],
            ["saw", Color.black, Color.rand],
            ["noise", Color.black, Color.rand],
            ["pulse", Color.black, Color.rand]
        ])
        .action_({ arg butt;
            butt.value.postln;
        });
w.front;
)

b.valueAction = 1;