# Xournal++ HTR

Developing [handwritten text recognition](https://en.wikipedia.org/wiki/Handwriting_recognition) for [Xournal++](https://github.com/xournalpp/xournalpp).

*Your contributions are greatly appreciated!*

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
and uninstall: [installation](installation_user.md).

Or paste this into your coding agent:

```text
Install Xournal++ HTR on this computer, following https://lellep.xyz/xournalpp_htr/installation_user/ and verify it with its doctor command.
```

## Xournal++ HTR in 90 seconds

<div align="center">

<iframe width="560" height="315" src="https://www.youtube.com/embed/boXm7lPFSRQ?si=Yg8tLBs-_1BtQKrU" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

<br>

<i>(<a href="https://www.youtube.com/watch?v=boXm7lPFSRQ?utm_source=docs&utm_medium=docs&utm_campaign=docs">Click here to get to video on YouTube.</a>)</i>

</div>

## Demo

Try out Xournal++ HTR without any installation by using our [online demo](https://huggingface.co/spaces/PellelNitram/xournalpp_htr)! 🥳

## Why Handwritten Text Recognition for Xournal++?

A key benefit of digital note-taking is searchability, which digital handwritten notes lack
without [handwritten text recognition (HTR)](https://en.wikipedia.org/wiki/Handwriting_recognition).
While many commercial apps offer this feature, no open-source, privacy-focused handwriting
app does - until now.

The **Xournal++ HTR** project aims to bring on-device handwriting recognition to
[Xournal++](https://xournalpp.github.io/), a leading open-source note-taking platform.
This will make handwritten notes searchable while ensuring user privacy through local data
processing.

## Content of these websites

These websites document Xournal++ HTR. In the navigation bar, you can find instructions on
how to install the project, use the project and more advanced topics like how you can contribute
code and own models. In the future, many of the documents will come with small videos to get you going quicker.

<!-- To assist you in training your own models, Xournal++ HTR comes with many helper functions and -->
<!-- convenience code infrastructure. -->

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

*(Also please consider starring the project on GitHub.)*