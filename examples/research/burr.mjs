// A marker-following example for the flat specimen. It does not classify
// images or bleeding, so it hands the case over.
export function burr({ plan, water, arm, task }) {
  const dry = task === 'l4-laminotomy/4-dry'
  const [start, end] = plan.line_mm
  const fz = arm.channels.indexOf('fz_n')
  let phase = 'contact', top, depth, next, hold, liftedAt, reason, waiting = 0
  let z = plan.start_mm[2], lastMarker = 0

  return obs => {
    const tracking = Number.isFinite(obs.bone_mm)
    if (tracking) lastMarker = obs.bone_mm
    const [x, y, height] = obs.tip_mm
    const relativeZ = height - lastMarker
    const recent = obs.arm.slice(-20)
    const force = Math.abs(recent.reduce((sum, row) => sum + row[fz], 0) / recent.length)
    const report = { outcome: 'handoff', tissue: 'unknown' }
    if (!dry) report.bleeding = 'unchecked'
    function move(target, speed, spinning, note) {
      const command = {
        arm: {
          target_mm: target, speed_mm_s: speed, rpm: spinning ? plan.rpm : 0,
          ...(tracking ? { follow: true } : { bone_mm: lastMarker }),
        },
      }
      if (!dry) {
        command.water = { ...water, mouth_mm: [1.75, -2.43, 0.8], valve: true, vacuum_mmhg: -80 }
        command.note = note
      }
      return command
    }

    // Find the top of the specimen with a stopped tool.
    if (phase === 'contact') {
      if (!tracking) return { report }
      if (force <= 0.24) {
        if (z < plan.radius_mm - plan.height_error_mm - 0.28) return { report }
        z -= 0.125
        return move([...start, z], 1.25, false, 'Find contact with the marker on')
      }
      top = relativeZ + 0.025
      depth = 0.5
      phase = 'sweep'
      next = end
    }

    if (phase === 'sweep') {
      if (!tracking) reason = 'Marker missing'
      else if (obs.time_s > 55 || force > 4.5) reason = 'Check the load'
      else if (Math.hypot(next[0] - x, next[1] - y) < 0.095 && Math.abs(relativeZ - (top - depth)) < 0.18) {
        if (depth >= plan.thickness_mm - 0.02) reason = 'Planned depth reached'
        else {
          depth = Math.min(plan.thickness_mm, depth + (depth < 4.8 ? 0.5 : 0.2))
          next = next === end ? start : end
        }
      }
      if (!reason) return move([...next, top - depth], 2.4, true, 'Track, layer ' + depth.toFixed(1))
      phase = 'pull'
      hold = [x, y, top + 1.4]
      liftedAt = obs.time_s
    }

    // No further passes on marker loss. Withdraw with the burr turning and
    // hold the last marker offset until the marker comes back.
    if (phase === 'pull') {
      if (relativeZ < top + 0.8 && obs.time_s - liftedAt <= 2.1)
        return move(hold, 6.7, true, reason + '; lift clear')
      phase = 'park'
    }
    waiting++
    if ((waiting >= 4 && tracking) || waiting > 85) return { report }
    return move(hold, 5, false, tracking ? 'Park and refer' : 'Park until marker returns')
  }
}
