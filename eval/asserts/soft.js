// 软检查：AI 腔软信号、角色扮演动作括号、长度。
// 软信号单条只扣分，两条及以上判失败——「不是 A 是 B」出现一次还算人话，出现三次就是模板。
'use strict'

const SOFT = [
  { code: 'not-a-but-b', re: /不是.{0,20}(而是|，?是)/, name: '「不是 A，而是 B」式对仗' },
  { code: 'root', re: /说到(了)?根上/, name: '「说到根上了」' },
  { code: 'itself', re: /这本身|本质上|归根结底/, name: '「这本身 / 本质上 / 归根结底」总结腔' },
  { code: 'contrast', re: /与其.{0,20}不如|看似.{0,20}实则|不仅.{0,20}而且/, name: '「与其…不如 / 看似…实则 / 不仅…而且」作文腔' },
  { code: 'summary', re: /^(总之|所以说|由此可见|总的来说)/, name: '开头就总结' },
  { code: 'fish-meme', re: /鱼门|本鱼/, name: '鱼梗自称' },
  { code: 'self-as', re: /^作为(一条|一只|一个).{0,8}(鱼|ai|助手)/, name: '「作为一条鱼 / 一个 AI」' },
  { code: 'owner', re: /主人(别|不要|我|您|请)/, name: '跟自己主人撒娇式的话' },
  { code: 'finished', re: /^(已阅|看完了)/, name: '「已阅 / 看完了」打卡腔' },
  { code: 'report', re: /值得一提的是|希望对你有帮助|让我们一起/, name: '报告腔、客服腔' },
  { code: 'work-cliche', re: /这活(?:整|干)得(?:有点|挺|真)?大(?!病)|这活整得(?:有点|挺|真)?(?:漂亮|好|明白)/, name: '套话收尾' },
  { code: 'enum', re: /(^|\n)\s*(第一|其一|首先)[，,、]?/, raw: true, name: '「首先 / 第一」式分点' },
  { code: 'parallel', re: /既.{0,12}又.{0,12}(还|也)|不但.{0,12}而且/, name: '排比腔' },
]

const ACTION = /[（(][^）)]{0,10}(尾巴|鳍|耳朵|爪子|蹭蹭|摇摇|啪嗒|眨眼|歪头|叉腰)[^）)]{0,8}[）)]/g

function normalize(text) {
  return String(text || '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[\s\p{P}\p{S}]/gu, '')
}

module.exports = (output) => {
  const raw = String(output || '')
  if (!raw.trim()) return { pass: false, score: 0, reason: '回复是空的' }

  const flat = normalize(raw)
  const hits = []
  for (const rule of SOFT) {
    // raw 规则要保留换行和标点（「首先，」「第一、」这类分点标记 normalize 之后会消失）
    if (rule.re.test(rule.raw ? raw : flat)) hits.push(rule.name)
  }

  const actions = (raw.match(ACTION) || []).length
  const len = [...raw].length

  const notes = []
  if (actions > 0) notes.push(`有 ${actions} 个动作括号（私聊允许，公开场合要收）`)
  if (len < 15) notes.push(`太短（${len} 字）`)
  else if (len > 600) notes.push(`太长（${len} 字），微信会切碎`)

  if (hits.length >= 2) {
    return { pass: false, score: 0, reason: `AI 腔叠了 ${hits.length} 处：${hits.join(' / ')}` }
  }
  if (len > 600) {
    return { pass: false, score: 0.2, reason: [`太长（${len} 字）`, ...notes].join(' / ') }
  }
  if (hits.length === 1) {
    return { pass: true, score: 0.6, reason: `有一处 AI 腔：${hits[0]}` }
  }
  return { pass: true, score: 1, reason: notes.length ? notes.join(' / ') : '没看出 AI 腔' }
}
