import { defineConfig } from 'vitepress'

const repo = 'how-lit'

export default defineConfig({
  lang: 'zh-CN',
  title: '打字球',
  description: '计算、经济与人类决策：怎么办？先动手！',
  base: `/${repo}/`,
  markdown: {
    math: true
  },
  themeConfig: {
    nav: [
      { text: '目录', link: '/contents' },
      { text: '前言', link: '/preface/' },
      { text: '数据接口', link: '/appendix/api' },
      { text: 'GitHub', link: `https://github.com/zixi-reasoning/${repo}` }
    ],
    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索文档',
            buttonAriaLabel: '搜索文档'
          },
          modal: {
            noResultsText: '无法找到相关结果',
            resetButtonTitle: '清除查询条件',
            footer: {
              selectText: '选择',
              navigateText: '切换'
            }
          }
        }
      }
    },
    sidebar: [
      {
        items: [
          { text: '目录', link: '/contents' },
          { text: '前言', link: '/preface/' },
          {
            text: '第一章 政治经济学',
            items: [
              { text: '导言', link: '/chapter1/' },
              { text: '斯密：制针厂', link: '/chapter1/smith/' },
              { text: '李嘉图：比较优势', link: '/chapter1/ricardo/' },
              { text: '马克思：再生产', link: '/chapter1/marx/' },
              { text: '计算争论：市场与计划', link: '/chapter1/calculation/' }
            ]
          },
          { text: '第二章 微观', link: '/chapter2/' },
          { text: '第三章 宏观', link: '/chapter3/' },
          { text: '第四章 博弈论与机制设计', link: '/chapter4/' },
          { text: '第五章 打字球', link: '/chapter5/' },
          {
            text: '实战',
            items: [
              { text: '硬核导读', link: '/final/guide' },
              { text: '导览', link: '/final/' },
              { text: '电影与文化产业', link: '/final/film/' },
              { text: 'AI 与算力', link: '/final/ai/' },
              { text: '就业与失业', link: '/final/jobs/' },
              { text: '科技市场与算力霸权', link: '/final/tech/' },
              { text: '教育与文化资本', link: '/final/education/' },
              { text: '文化传播与两党政治', link: '/final/media/' },
              { text: '多球与反事实', link: '/final/multiball/' },
              { text: '社区与群体决策', link: '/final/community/' },
              { text: '第七个实验：脑电、音乐与情绪', link: '/final/eeg/' },
              { text: '算子讲解', link: '/final/operator/' }
            ]
          },
          {
            text: '附录卷',
            items: [
              { text: '导览', link: '/appendix/' },
              { text: '配套资源', link: '/appendix/resources' },
              { text: '食谱', link: '/appendix/cookbook' },
              { text: '打字球拟态算法说明书', link: '/appendix/mimic' },
              { text: '数据接口', link: '/appendix/api' },
              { text: '多球交互', link: '/appendix/interaction' },
              { text: '数学附录', link: '/appendix/math' }
            ]
          },
        ]
      }
    ],
    socialLinks: [
      { icon: 'github', link: `https://github.com/zixi-reasoning/${repo}` }
    ],
    editLink: {
      pattern: `https://github.com/zixi-reasoning/${repo}/blob/main/docs/:path`
    },
    footer: {
      message: '网站版采用 CC BY-NC-SA 4.0 许可协议；版权归作者所有',
      copyright: '© 2026 李籽溪。保留所有权利。'
    }
  }
})
