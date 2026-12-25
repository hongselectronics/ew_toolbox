-- ew_toolbox live bridge: add (or re-add) the event that runs ewtb_snap.lua every second.
-- Run once in the Lua console with the scenario open in the editor:  ScenEdit_RunScript('ewtb_install.lua')
-- Save the scenario afterwards to keep the event. ewtb_uninstall.lua takes it out again.
local EVENT, TRIGGER, ACTION = 'EWTB bridge', 'EWTB bridge tick', 'EWTB bridge snapshot'

local function try(label, f, ...)
  local ok, res = pcall(f, ...)
  print(string.format('%-28s %s', label, ok and 'ok' or ('failed: ' .. tostring(res))))
  return ok, res
end

-- take out an earlier copy first (an action cannot be removed while an event uses it)
pcall(ScenEdit_SetEvent, EVENT, {mode = 'remove'})
pcall(ScenEdit_SetTrigger, {mode = 'remove', description = TRIGGER})
pcall(ScenEdit_SetAction, {mode = 'remove', description = ACTION})

try('trigger (every 1 s)', ScenEdit_SetTrigger, {mode = 'add', type = 'RegularTime', name = TRIGGER, interval = 1})
try('action (run ewtb_snap.lua)', ScenEdit_SetAction, {mode = 'add', type = 'LuaScript', name = ACTION,
                                                         ScriptText = "ScenEdit_RunScript('ewtb_snap.lua')"})
try('event', ScenEdit_SetEvent, EVENT, {mode = 'add', isActive = true, isRepeatable = true, isShown = false})
try('event <- trigger', ScenEdit_SetEventTrigger, EVENT, {mode = 'add', description = TRIGGER})
try('event <- action', ScenEdit_SetEventAction, EVENT, {mode = 'add', description = ACTION})

local ok, listed = pcall(ScenEdit_SetTrigger, {mode = 'list', description = TRIGGER})
if ok then print('trigger as CMO stored it: ' .. tostring(listed)) end

-- one snapshot now, so the file exists straight away
EWTB_LAST = nil
local okRun = ScenEdit_RunScript('ewtb_snap.lua')
print('first snapshot: ' .. tostring(EWTB_RECORDS or 0) .. ' records' .. (okRun and '' or ' (ewtb_snap.lua did not run)'))
print('Done. Start or resume the scenario; ImportExport\\ewtb_live.inst updates every ' .. tostring(EWTB_PERIOD or 2) .. ' s of scenario time.')
