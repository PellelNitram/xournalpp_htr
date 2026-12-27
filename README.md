<div align="center">

# Xournal++ HTR

[![🤗 Try demo on Hugging Face](https://img.shields.io/badge/🤗%20Try%20demo%20on-Hugging%20Face-orange)](https://huggingface.co/spaces/PellelNitram/xournalpp_htr)
[![python](https://img.shields.io/badge/-Python_3.10-blue?logo=python&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/ashleve/lightning-hydra-template/pulls)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![PyTorch Model](https://img.shields.io/badge/PyTorch%20Model-red.svg)](https://github.com/PellelNitram/OnlineHTR)
[![Documentation](https://img.shields.io/badge/Documentation-green.svg)](https://lellep.xyz/xournalpp_htr/)

Developing [handwritten text recognition](https://en.wikipedia.org/wiki/Handwriting_recognition) for [Xournal++](https://github.com/xournalpp/xournalpp).

*Your contributions are greatly appreciated!*

</div>

## Install

With Xournal++ 1.2 or later. On Linux:

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash
```

On Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "iex ((New-Object Net.WebClient).DownloadString('https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1'))"
```

Then restart Xournal++ and press `Ctrl+F1` on a saved note. Requirements, update
and uninstall: [installation](https://lellep.xyz/xournalpp_htr/installation_user/).

Or paste this into your coding agent:

```text
Install Xournal++ HTR on this computer, following https://lellep.xyz/xournalpp_htr/installation_user/ and verify it with its doctor command.
```

## Xournal++ HTR in 90 seconds

<div align="center">

[![YouTube](http://i.ytimg.com/vi/boXm7lPFSRQ/hqdefault.jpg)](https://www.youtube.com/watch?v=boXm7lPFSRQ)

*([Click on image or here to get to video](https://www.youtube.com/watch?v=boXm7lPFSRQ?utm_source=github&utm_medium=readme&utm_campaign=github_readme).)*

</div>

## Online Demo

Try our no-installation online demo on HuggingFace: [🤗 Demo](https://huggingface.co/spaces/PellelNitram/xournalpp_htr), and see it in action in this [demo video](https://www.youtube.com/watch?v=rwHbacjjAS8)!

## Usage

For up-to-date usage instructions, for both users and developers, please visit [the main documentation](https://lellep.xyz/xournalpp_htr/).

## Contributions

Visit [this page](https://lellep.xyz/xournalpp_htr/contributing) of the [main documentation](https://lellep.xyz/xournalpp_htr) to learn how to best contribute to this project.

Thanks! :-)

## Cite

If you are using Xournal++ HTR for your research, I'd appreciate if you could cite it. Use:

```
@software{Lellep_Xournalpp_HTR,
  author = {Lellep, Martin},
  title = {xournalpp_htr},
  url = {https://github.com/PellelNitram/xournalpp_htr},
  license = {GPL-2.0},
}
```

(Also consider starring the project on GitHub.)

## Acknowledgements

I would like to thank [Leonard Salewski](https://twitter.com/L_Salewski) and [Jonathan Prexl](https://scholar.google.com/citations?user=pqep1wkAAAAJ&hl=en) for useful discussions, [Harald Scheidl](https://github.com/githubharald/) for making his repositories about handwritten text recognition public ([SimpleHTR](https://github.com/githubharald/SimpleHTR), [WordDetectorNN](https://github.com/githubharald/WordDetectorNN) and [HTRPipeline](https://github.com/githubharald/HTRPipeline)) and the [School of Physics and Astronomy](https://www.ph.ed.ac.uk/) at [The University of Edinburgh](https://www.ed.ac.uk/) for providing compute power. Thanks Patrick Kidger for providing great example Github repository templates, see e.g. [equinox](https://github.com/patrick-kidger/equinox).

## Funding

This project is mostly a solo project and I love to work on it.

However, it is both a large time commitment and requires compute resources for training models.

If you think this project is valuable and want to express your gratitute, then please feel free to buy me a virtual coffee [here](https://ko-fi.com/martin_l) :-).

Thanks!!
