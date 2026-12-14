# Parameter Execute DAT watching the RVM Bridge component's custom parameters.

def onValueChange(par, prev):
	op('rvm_logic').module.push_par(parent(), par)
	return

def onPulse(par):
	op('rvm_logic').module.on_pulse(parent(), par)
	return
