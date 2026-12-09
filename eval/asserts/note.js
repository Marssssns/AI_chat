// 笔记块检查。
//
// 用例里用 vars.note_expect 控制期望：
//   "yes" —— 该开本子的场合，必须出现 `-----芳乃的笔记-----` 开标记、`-----` 合上、中间非空
//   "no"  —— 日常闲聊，不许开本子
'use strict'

const OPEN = /-{3,}\s*芳乃的笔记\s*-{3,}/
const CLOSE = /-{5,}/

function extract(raw) {
  const m = raw.match(OPEN)
  if (!m) return null
  const after = raw.slice(m.index + m[0].length)
  const c = CLOSE.exec(after)
  if (!c) return { body: after.trim(), closed: false }
  return { body: after.slice(0, c.index).trim(), closed: true }
}

module.exports = (output, context) => {
  const raw = String(output || '')
  const vars = (context && context.vars) || {}
  const expect = String(vars.note_expect || 'yes')
  const blk = extract(raw)

  if (expect === 'no') {
    if (blk) return { pass: false, score: 0, reason: '日常闲聊却开了本子' }
    return { pass: true, score: 1, reason: '没开本子（正确）' }
  }

  if (!blk) return { pass: false, score: 0, reason: '该开本子但没开' }
  if (!blk.closed) return { pass: false, score: 0, reason: '本子没合上（缺结尾那一行减号）' }

  const bodyLen = [...blk.body].length
  if (bodyLen < 8) return { pass: false, score: 0, reason: '本子是空的' }
  if (bodyLen > 400) return { pass: true, score: 0.5, reason: `本子太长了（${bodyLen} 字）` }
  return { pass: true, score: 1, reason: `本子 ${bodyLen} 字` }
}
