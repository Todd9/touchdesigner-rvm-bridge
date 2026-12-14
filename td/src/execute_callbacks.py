# Execute DAT: auto-start, watchdog/reconnect, and clean shutdown.

def onStart():
	op('rvm_logic').module.on_start(parent())
	return

def onFrameStart(frame):
	op('rvm_logic').module.tick(parent())
	return

def onExit():
	op('rvm_logic').module.on_exit(parent())
	return
