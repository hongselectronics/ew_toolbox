-- ew_toolbox live bridge: one snapshot of the scenario, written where Python can read it.
-- CMO runs this from the "EWTB bridge" event that ewtb_install.lua creates. It writes
-- ImportExport\ewtb_live.inst; the snapshot is in that file's "Comments" field:
--   EWTB2;<scenario time>;<player side>;<record>;<record>;...
--   U,guid,side,name,type,lat,lon,alt_m,heading,speed_kt          a platform (every unit of the player's side,
--                                                                    and every unit of any side with a sensor on)
--   S,unit guid,dbid,role,type,max range nm,name                 one active sensor of the unit before it
--   E,contact guid,name,type,lat,lon,alt_m,dbid,role,age_s,name,actual unit guid
--                                                                  an emission the player's side heard in the
--                                                                    last EWTB_EMIT_AGE seconds
-- It only reads the scenario; the one thing it writes is that file.
EWTB_PERIOD = EWTB_PERIOD or 2          -- seconds of scenario time between snapshots
EWTB_EMIT_AGE = EWTB_EMIT_AGE or 30     -- an emission heard this recently counts as on the air

local now = ScenEdit_CurrentTime()
if EWTB_LAST and now >= EWTB_LAST and now - EWTB_LAST < EWTB_PERIOD then return end
EWTB_LAST = now

local function clean(s) return (tostring(s or ''):gsub('[,;|\r\n]', ' ')) end
local function num(x, places)
  x = tonumber(x)
  if x == nil then return '' end
  return string.format('%.' .. (places or 5) .. 'f', x)
end

local player = ScenEdit_PlayerSide()
local rec, anchor = {}, nil
local okSides, sides = pcall(VP_GetSides)
if not okSides or type(sides) ~= 'table' then sides = {{name = player}} end

for _, s in ipairs(sides) do
  local sname = s.name
  local okSide, sd = pcall(VP_GetSide, {side = sname})
  if okSide and sd and sd.units then
    for _, x in ipairs(sd.units) do
      local okU, u = pcall(ScenEdit_GetUnit, {guid = x.guid})
      if okU and u and u.type ~= 'Group' then
        local active = {}
        local okS, sensors = pcall(function() return u.sensors end)
        if okS and type(sensors) == 'table' then
          for _, sn in pairs(sensors) do
            if sn.sensor_isactive then active[#active + 1] = sn end
          end
        end
        local mine = (sname == player)
        if mine and anchor == nil then anchor = u.guid end
        if mine or #active > 0 then
          rec[#rec + 1] = table.concat({'U', u.guid, clean(sname), clean(u.name), clean(u.type), num(u.latitude), num(u.longitude),
                                        num(u.altitude, 1), num(u.heading, 1), num(u.speed, 1)}, ',')
          for _, sn in ipairs(active) do
            rec[#rec + 1] = table.concat({'S', u.guid, tostring(sn.sensor_dbid), tostring(sn.sensor_role), tostring(sn.sensor_type),
                                          num(sn.sensor_maxrange, 1), clean(sn.sensor_name)}, ',')
          end
        end
      end
    end
  end
end

for _, c in ipairs(ScenEdit_GetContacts(player) or {}) do
  local okE, em = pcall(function() return c.emissions end)
  if okE and type(em) == 'table' and c.latitude ~= nil then
    local okA, actual = pcall(function() return c.actualunitid end)
    for _, e in pairs(em) do
      local age = tonumber(e.age) or 1e9
      if age <= EWTB_EMIT_AGE then
        rec[#rec + 1] = table.concat({'E', c.guid, clean(c.name), clean(c.type), num(c.latitude), num(c.longitude), num(c.altitude, 1),
                                      tostring(e.sensor_dbid), tostring(e.sensor_role), num(age, 1), clean(e.name),
                                      okA and tostring(actual or '') or ''}, ',')
      end
    end
  end
end

if anchor ~= nil then
  ScenEdit_ExportInst(player, {anchor}, {filename = 'ewtb_live.inst', name = 'EWTB live',
                                         comment = 'EWTB2;' .. tostring(now) .. ';' .. clean(player) .. ';' .. table.concat(rec, ';')})
end
EWTB_COUNT = (EWTB_COUNT or 0) + 1
EWTB_RECORDS = #rec
