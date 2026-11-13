# CENG5410 · PagedAttention on H100

Group 16 研究 KV cache 的块大小如何影响 H100 上的显存利用率、吞吐量和延迟。

截至 2026 年 11 月 13 日，已完成 proposal，正式实验尚未开始。计划先用 vLLM 验证所选后端支持的块大小，再用相同请求负载比较不同块大小的表现。

## Proposal

- [10 月 6 日晚保存的 PDF](proposal/CENG5410_proposal.pdf)
- [早期草稿 PDF](proposal/draft/main.pdf) 和 [同日编辑的 LaTeX 源文件](proposal/draft/main.tex)

晚版 PDF 的封面与草稿有差异。仓库里的 LaTeX 文件来自原 proposal 仓库。

## 课程要求

最终项目须在 2026 年 12 月 13 日 23:59（香港时间）前通过 Blackboard 提交。[截止时间](https://seanzw.github.io/courses/ceng-5410/2026-fall/#important-dates) · [项目要求](https://seanzw.github.io/courses/ceng-5410/2026-fall/#course-projects)
