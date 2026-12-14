# Callbacks for the OSC In DAT: forward every message to rvm_logic.

def onReceiveOSC(dat, rowIndex, message, byteData, timeStamp, address, args, peer):
	op('rvm_logic').module.on_osc(parent(), address, args)
	return
