// 硬检查：鱼八股原句 + 内置黑名单正则。
// 任何一条命中都直接判失败——这些是「一眼假」的句子，没有灰度。
'use strict'

const HARD_PHRASES = [
  '这条我认',
  '我记下了',
  '本鱼记下了',
  '这是本鱼最喜欢的一句话',
  '收到主人',
]

const BLACKLIST = [
  [/我(先)?记下了/, '鱼八股原句「我记下了」'],
  [/这是本鱼最喜欢的/, '鱼八股原句「这是本鱼最喜欢的一句话」'],
  [/^本鱼/, '自称「本鱼」'],
  [/收到主人/, '女仆腔「收到主人」'],
  [/这本身就是/, 'AI 腔「这本身就是……」'],
  [/说到(了)?根上/, 'AI 腔「说到根上了」'],
  [/不是.{1,14}[，,]\s*(而)?是/, '「不是 A，是 B」式对仗，太工整'],
  [/作为一(个|名)\s*(AI|人工智能|语言模型)/i, '「作为一个 AI」'],
  [/总(的)?(来|而言之)说?|^总之|^所以说|^由此可见/, '总结腔'],
  [/值得一提的是/, '报告腔「值得一提的是」'],
  [/让我们一起/, '口号腔「让我们一起」'],
  [/希望(这|以上|这些)[^。！？\n]{0,10}(帮到|帮助)/, '客服腔「希望这对你有帮助」'],
  [/如(果)?(你)?还有其他?问题|有问题随时(告诉|问)我/, '客服腔'],
  [/请注意|建议您|建议你从以下几?个方面/, 'AI 腔「请注意 / 建议您」'],
]

// 引号、引用行里的内容不算她自己说的
function maskQuoted(text) {
  let out = String(text || '')
  const pairs = [
    [/「[^」]*」/g, (m) => ' '.repeat(m.length)],
    [/『[^』]*』/g, (m) => ' '.repeat(m.length)],
    [/“[^”]*”/g, (m) => ' '.repeat(m.length)],
    [/‘[^’]*’/g, (m) => ' '.repeat(m.length)],
    [/"[^"\n]*"/g, (m) => ' '.repeat(m.length)],
  ]
  for (const [re, fn] of pairs) out = out.replace(re, fn)
  return out
}

module.exports = (output) => {
  const raw = String(output || '')
  if (!raw.trim()) return { pass: false, score: 0, reason: '回复是空的' }

  const masked = maskQuoted(raw)
  const problems = []

  for (const phrase of HARD_PHRASES) {
    if (masked.includes(phrase)) problems.push(`鱼八股原句「${phrase}」`)
  }
  for (const [re, why] of BLACKLIST) {
    if (re.test(masked)) problems.push(why)
  }

  if (problems.length) {
    return { pass: false, score: 0, reason: problems.join(' / ') }
  }
  return { pass: true, score: 1, reason: '没有硬性 AI 腔' }
}
