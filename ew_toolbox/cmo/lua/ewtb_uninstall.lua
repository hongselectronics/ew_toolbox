-- ew_toolbox live bridge: remove the event, trigger and action that ewtb_install.lua added.
-- ScenEdit_RunScript('ewtb_uninstall.lua'), then save the scenario.
local EVENT, TRIGGER, ACTION = 'EWTB bridge', 'EWTB bridge tick', 'EWTB bridge snapshot'
for _, step in ipairs({{'event', ScenEdit_SetEvent, EVENT, {mode = 'remove'}},
                       {'trigger', ScenEdit_SetTrigger, {mode = 'remove', description = TRIGGER}},
                       {'action', ScenEdit_SetAction, {mode = 'remove', description = ACTION}}}) do
  local ok, res = pcall(step[2], step[3], step[4])
  print(step[1] .. ': ' .. (ok and 'removed' or ('not removed: ' .. tostring(res))))
end
