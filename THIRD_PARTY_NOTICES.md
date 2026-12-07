# Third-party code

`ntdiff/eval/_mathqa.py` (also `experiments/_shared/vendor/mathqa.py`),
`ntdiff/controls/_st_numpy.py` (also `experiments/_shared/vendor/st_numpy.py`) and
`ntdiff/sources/_vendor/{apply_edit.py,st_numpy.py}` are from
RikiyaT/lm_understand-logs, exp8_math/code, as vendored by the source release.
The grader's original module header and its MATH normalisation attribution
remain in the file. The unreleased mcqa dependency was already replaced by a
restatement of its repetitive-end rule in the supplied source.

MIT License

Copyright (c) the authors of "LLMs can understand and write neural network weights"

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The embedded string-equivalence helpers additionally retain the source's
attribution to hendrycks/math (MIT), revision 985bdc16. Model checkpoints,
training text and dataset licenses are separate from this software license.

`ntdiff/sources/_vendor/edits/p50c/` (GPT-6 Astra's evaluated weight edit of Qwen3.5-0.8B, an exact diff
from Qwen/Qwen3.5-0.8B revision 2fc06364715b967f1860aea9cf38778875588b17) and
`ntdiff/sources/_vendor/{text_config.json,chat_template.jinja,tokenizer_config.json,generation_config.json}`
(the text-only export the experiment evaluated) are from RikiyaT/lm_understand-logs, exp8_math/runs/p50c/edit/ and
exp8_math/base_model/Qwen3.5-0.8B-text/, under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), unchanged.
