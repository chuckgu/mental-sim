// A practice controller for the simulated punch. Only observation fields are
// available here. Use your own policy in place of this function.
export function punch({ plan, hz }) {
  const rows = plan.rows_mm.map(z => ({ z, edge: plan.edge_mm, nibble: false }))
  const [outside, raised] = plan.start_mm
  const goal = plan.far_mm + plan.side_error_mm + plan.rim_mm
  let index = 0, phase = 'align', zero, reference, bites = 0, stuck = 0, previous
  const near = (a, b) => Math.abs(a - b) < 0.025

  return obs => {
    const [x, y, z] = obs.tip_mm
    const row = rows[index]
    const recent = obs.force.slice(-24)
    const force = recent[0].map((_, i) => recent.reduce((sum, f) => sum + f[i], 0) / recent.length)
    zero ??= force
    const lateral = Math.hypot(force[0] - zero[0], force[2] - zero[2])
    const vertical = force[1] - zero[1]
    const handoff = { report: 'handoff' }
    function move(vx, vy, vz, note, close = false) {
      const limit = plan.speed_mm_s
      return {
        velocity_mm_s: [vx, vy, vz].map(v => Math.min(limit, Math.max(-limit, v))),
        water_cm: plan.water_cm, close, lens: 'above', note,
        look: close || Math.round(obs.time_s * hz) % 10 === 0,
      }
    }
    function go(a, b, c, note) {
      return move((a - x) * hz, (b - y) * hz, (c - z) * hz, note)
    }

    const position = obs.tip_mm.join(',')
    stuck = previous === position && obs.jaws === 'open' ? stuck + 1 : 0
    previous = position
    if (stuck >= 6 || obs.time_s >= plan.limit_s - 1 || bites > 25) return handoff
    if (obs.jaws === 'closing') return move(0, 0, 0, 'Keep still while the jaws close')
    if (phase === 'leave' || obs.jaws === 'full') {
      if (!near(x, outside)) return go(outside, y, z, 'Pull out to clear the jaws')
      if (obs.jaws !== 'open') {
        if (y < plan.raised_mm) return go(outside, raised, z, 'Raise the full jaws outside')
        return move(0, 0, 0, 'Empty outside')
      }
      if (rows.every(r => r.edge >= goal - 0.025)) return { report: 'removed' }
      do { index = (index + 1) % rows.length } while (rows[index].edge >= goal - 0.025)
      phase = 'align'
      return move(0, 0, 0, 'Choose the next row')
    }

    // Change row first. Lowering the jaws before reaching z can block the move.
    if (phase === 'align') {
      const height = row.y ?? (-plan.height_error_mm - 0.16)
      if (!near(z, row.z)) return go(outside, raised, row.z, 'Change rows with the jaws high')
      if (!near(y, height)) return go(outside, height, row.z, 'Align outside with row ' + (index + 1))
      phase = row.y === undefined ? 'edge' : 'pass'
    }

    // level: enter a little, then find the underside by feel at this row.
    if (phase === 'edge') {
      const edge = plan.edge_mm + 0.43
      if (!near(x, edge)) return go(edge, y, z, 'Find the underside of this row')
      phase = 'measure'
      reference = vertical
    }
    if (phase === 'measure') {
      if (Math.abs(vertical - reference) < 0.105) {
        if (y > plan.height_error_mm + 0.35) return handoff
        return move(0, 0.4, 0, 'Touch the underside')
      }
      row.y = y - 0.09
      phase = 'pass'
      return go(x, row.y, z, 'Back off a little after contact')
    }

    // feel and nibble: stop advancing on lateral force. Shorten the next
    // bite in this row if the load was high. These are example settings.
    const target = Math.min(row.edge + (row.nibble ? 0.26 : 2.6), goal)
    const loaded = lateral > 0.106 || Math.abs(vertical) > 0.38
    if (loaded || x >= target - 0.02) {
      if (x <= row.edge + 0.02 || lateral > 0.55) return handoff
      row.edge = x
      row.nibble = loaded
      phase = 'leave'
      bites++
      return move(0, 0, 0, loaded ? 'Bite where the side load appeared' : 'End this short pass', true)
    }
    const speed = x < row.edge - 0.8 ? 4.8 : 2.5
    return move(Math.min(speed, (target - x) * hz), 0, 0,
      row.nibble ? 'Nibble less than 0.3 mm' : 'Advance at the measured height')
  }
}
