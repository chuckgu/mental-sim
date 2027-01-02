// Run from the repository root. Studio is the child process. Only its stdin
// carries our replies. No packages or Python imports are needed in the robot.
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { createInterface } from 'node:readline'
import { punch } from './punch.mjs'
import { burr } from './burr.mjs'

const policies = {
  'l4-flavectomy/2': punch,
  'l4-laminotomy/4': burr,
  'l4-laminotomy/4-dry': burr,
}

const args = process.argv.slice(2)
const supported = ['flavectomy', 'laminotomy', 'dry'].includes(args[0]) ||
  (args[0] === 'exam' && args[1] === 'run')
if (!supported || args.includes('--help') || args.includes('-h')) {
  console.error('Run from the repository root with the arguments that come after ./studio.')
  console.error('node examples/research/robot.mjs flavectomy --task l4-flavectomy/2 --practice --case q09.f2 --agent my-js --folder .build/ligament')
  console.error('node examples/research/robot.mjs laminotomy --task l4-laminotomy/4 --practice --case p02.4 --agent move-js --folder .build/breath')
  console.error('node examples/research/robot.mjs dry --stdio --case p02.4')
  console.error('node examples/research/robot.mjs exam run .build/ligament-round --agent visitor-js')
  if (!args.includes('--help') && !args.includes('-h')) process.exitCode = 2
} else {
  const studio = spawn('./studio', args, { stdio: ['pipe', 'pipe', 'inherit'] })
  const exited = new Promise(resolve => studio.once('close', resolve))
  studio.on('error', error => console.error('Start Studio from the repository root:', error.message))
  // The host can close its pipe after rejecting a reply or reaching a deadline.
  studio.stdin.on('error', error => {
    console.error('Reply pipe closed:', error.message)
    process.exitCode = 1
  })
  const input = createInterface({ input: studio.stdout, crlfDelay: Infinity })
  let hello, decide, completed = false
  try {
    for await (const line of input) {
      const message = JSON.parse(line)
      switch (message.type) {
        case 'hello':
          hello = message
          if (!Object.hasOwn(policies, hello.task)) throw Error('Unsupported task ' + hello.task)
          console.error('Connected to', hello.task, 'for', hello.episodes, 'case(s)')
          if (!hello.episodes) console.error('Check your saved results before running again.')
          break
        case 'observe': {
          // Recreate the controller for each patient. Keep the original id
          // even when it does not restart at zero between patients.
          decide ??= policies[hello.task](hello)
          const reply = { ...decide(message.obs), id: message.id }
          if (!studio.stdin.write(JSON.stringify(reply) + '\n')) await once(studio.stdin, 'drain')
          break
        }
        case 'terminal':
          console.error('Episode', message.episode, 'ended:', message.end)
          decide = undefined
          break
        case 'complete':
          completed = true
          console.log(line)
          break
        default: throw Error('Unexpected message ' + message.type)
      }
    }
  } catch (error) {
    console.error('Robot:', error.message)
    process.exitCode = 1
  } finally {
    studio.stdin.end()
    const code = await exited
    if (code !== 0 || !completed) process.exitCode = code || 1
  }
}
