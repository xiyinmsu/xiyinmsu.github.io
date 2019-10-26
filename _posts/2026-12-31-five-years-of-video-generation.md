---
title: 'Five years of video generation: the race, the convergence and the divergence'
date: 2026-12-31
permalink: /posts/2026/12/five-years-of-video-generation/
excerpt: 'The written version of a talk on what happened in video generation from 2022 to 2026, and what it taught us: the architecture is in the paper, the data is the moat.'
share: false
---

Video generation has come a long way in five years. The clearest illustration is the famous example of [Will Smith eating spaghetti](https://www.youtube.com/watch?v=g_31_Kj0-NE). I have been fortunate to be part of that journey during my time at Meta. I worked on Make-A-Video (2022), Emu Video (2023), Movie Gen (2024), Native Video Editing (2025) and, briefly, Muse Video (2026) before I joined Physical Intelligence. 2026 has been an unusual year, both for the field and for me. I call it the year of divergence for video generation.

This blog is the written version of a talk I gave to the graduate students at Tsinghua University about what happened over those five years. Opinions are my own, and nothing here draws on confidential information from Meta or Physical Intelligence. I wrote this blog with help from AI and spent significant time to ensure its correctness. But there is still a chance I might have missed important work or gotten some facts wrong. If you find anything that needs updating, please let me know!

**Contents**

1. [2022: the race starts](#2022-the-race-starts)
2. [2023: latent diffusion](#2023-latent-diffusion)
3. [2024: Sora, the four-minute mile](#2024-sora-the-four-minute-mile)
4. [The hinge: it was the data](#the-hinge-it-was-the-data)
5. [2025: audio and controllability](#2025-audio-and-controllability)
6. [2026: the divergence](#2026-the-divergence)

## 2022: the race starts

Video generation is older than the current wave. The first GAN-based video models appeared in 2016, and for five years the field produced moving digits, short clips of simple human actions and little else. The turn came from images. On January 5, 2021, OpenAI announced [DALL-E](https://openai.com/index/dall-e/) and [CLIP](https://arxiv.org/abs/2103.00020) on the same day. DALL-E was a GPT-style autoregressive model over discrete image tokens, from a discrete VAE with an 8,192-token vocabulary. CLIP was a pair of encoders, one for images and one for text, trained on 400 million web image-caption pairs to place an image and its caption close in a shared embedding space. On April 6, 2022, [DALL-E 2](https://arxiv.org/abs/2204.06125) built on CLIP and switched to diffusion: a prior maps the CLIP text embedding to a CLIP image embedding, and a diffusion decoder plus two upsamplers turn it into a 1024x1024 image. [Imagen](https://arxiv.org/abs/2205.11487) followed in May and [Stable Diffusion](https://arxiv.org/abs/2112.10752) opened its weights in August. By the middle of 2022, image generation worked, and every major lab was asking the same question: could the same be done for video?

There were two camps in video generation. The first, as in DALL-E, tokenized video with a VQ-VAE or MAGVIT and predicted the tokens like language, autoregressively or masked: CogVideo, Phenaki, later VideoPoet. The second, as in DALL-E 2, denoised a continuous representation with a U-Net, usually inherited from an image model: Video Diffusion Models, Make-A-Video, Imagen Video, Video LDM. Both camps were credible, and the pace was set in a single week. On September 29, 2022, Meta released Make-A-Video, built on CLIP and a cascade of diffusion models. A week later, Google released two models on the same day with opposite architectures: [Imagen Video](https://arxiv.org/abs/2210.02303), a cascade of seven diffusion models, and [Phenaki](https://arxiv.org/abs/2210.02399), a video tokenizer with a masked transformer over the tokens.

Most of the effort behind Make-A-Video went into developing the image models and video models separately over several months. The decisive signal came when the image decoder, fine-tuned on video, produced its first convincing motion. About two weeks later the model was public. That is what the race felt like in 2022.

### Make-A-Video: motion without text-video pairs

The core idea of [Make-A-Video](https://make-a-video.github.io) was to borrow everything about language from an image model and learn only motion from videos. As shown in Figure 1, we trained a prior, as in DALL-E 2, to map the text embedding to an image embedding. The image decoder, a U-Net to generate 64x64 images, was inflated into a spatio-temporal U-Net: a 1D convolution over time after every 2D convolution, and a temporal attention after every spatial attention. The new layers were initialized as an identity mapping. The spatial and temporal layers were fine-tuned together on unlabeled video. The decoder produced 16 frames at 64x64 resolution; a frame-interpolation model increased it to 76 frames; a spatio-temporal super-resolution model took it to 256x256 resolution and a per-frame spatial super-resolution model to 768x768 resolution. The frame-interpolation model was fine-tuned from the spatio-temporal decoder, the two super-resolution models started from the image super-resolution models, and the final per-frame one used the same noise for every frame so that hallucinated detail stayed consistent across frames.

<figure id="fig-1">
  <img src="/images/blog/five-years-video-generation/make-a-video.svg" alt="Make-A-Video architecture: text encoder, prior and image decoder from the image model on top; spatio-temporal decoder, frame interpolation and two super-resolution stages below">
  <figcaption><strong>Figure 1.</strong> Make-A-Video. Teal: from the image model, trained on text-image pairs. Amber: the video stages, trained on unlabeled video. The spatio-temporal decoder starts from the image decoder’s weights.</figcaption>
</figure>

Evaluating a generative model is hard in two places: which prompts to test on, and how to judge the output. We fixed a set of 300 prompts collected on Amazon Mechanical Turk before any generation, and used pairwise human evaluation: raters see two videos side by side and pick the better one on quality and on faithfulness to the text. The harder problem in 2022 was finding anything to compare against. [CogVideo](https://arxiv.org/abs/2205.15868) was open source, so we ran it ourselves; Google’s [Video Diffusion Models](https://arxiv.org/abs/2204.03458) was not, so we ran its 28 project-page prompts through Make-A-Video. Make-A-Video won both axes by wide margins (Table 1). We also reported zero-shot FVD on UCF-101, which became the standard automatic comparison in later papers.

<figure id="tab-1" markdown="1">

| Comparison | Prompt set | Quality | Faithfulness |
| --- | --- | --- | --- |
| vs. Video Diffusion Models | 28 prompts from its project page | 84.4% | 78.1% |
| vs. CogVideo (Chinese) | DrawBench, 200 prompts | 76.9% | 73.4% |
| vs. CogVideo (English) | DrawBench, 200 prompts | 74.5% | 68.8% |
| vs. CogVideo (Chinese) | Our set, 300 prompts | 73.4% | 75.7% |
| vs. CogVideo (English) | Our set, 300 prompts | 77.2% | 71.2% |

<figcaption><strong>Table 1.</strong> Pairwise human evaluation results (Table 3 of the paper). The number shows the share of pairs in which the majority of five raters preferred Make-A-Video.</figcaption>
</figure>

Figure 2 shows samples from Make-A-Video. The artifacts are easy to see, but in 2022 getting plausible motion at all was encouraging. The same model also animates still images and generates variations of an existing video; the [project page](https://make-a-video.github.io) has examples.

<figure id="fig-2" style="display:flex;flex-wrap:wrap;gap:0.5em">
  <img src="/images/blog/five-years-video-generation/make-a-video/dog-superhero.webp" alt="Make-A-Video clip: a dog in a superhero outfit with a red cape flying through the sky" loading="lazy" style="width:calc(25% - 0.375em)">
  <img src="/images/blog/five-years-video-generation/make-a-video/teddy-painting.webp" alt="Make-A-Video clip: a teddy bear painting a portrait" loading="lazy" style="width:calc(25% - 0.375em)">
  <img src="/images/blog/five-years-video-generation/make-a-video/robot-dancing.webp" alt="Make-A-Video clip: a robot dancing in Times Square" loading="lazy" style="width:calc(25% - 0.375em)">
  <img src="/images/blog/five-years-video-generation/make-a-video/brush-canvas.webp" alt="Make-A-Video clip: an artist's brush painting on a canvas, close up" loading="lazy" style="width:calc(25% - 0.375em)">
  <figcaption style="width:100%"><strong>Figure 2.</strong> Make-A-Video samples at 4 seconds and 768x768 resolution. Prompts, from left to right: “A dog wearing a Superhero outfit with red cape flying through the sky”, “A teddy bear painting a portrait”, “Robot dancing in Times Square”, “An artist’s brush painting on a canvas, close up”. Clips from the <a href="https://make-a-video.github.io">project page</a>.</figcaption>
</figure>

## 2023: latent diffusion

### Why latents

Pixel diffusion with a U-Net is expensive. That is why the base model generates at a much lower resolution (64x64 in Make-A-Video, 40x24 in Imagen Video) and is followed by a cascade of super-resolution models that can be trained with a smaller model and on smaller local patches. A 512x512 image has 262,144 pixels and a five-second video of 720p at 24 fps is 110 million pixels, which makes single-stage pixel diffusion for video models at higher resolution impractical. With an 8x8 spatial compression, a 512x512 image or video frame becomes a 64x64 latent map for diffusion, which makes it much more tractable.

In 2023 most video generation shifted to latent diffusion, helped by the open release of Stable Diffusion in August 2022. Gen-1 and Gen-2 from Runway, ModelScope, [Video LDM](https://arxiv.org/abs/2304.08818), AnimateDiff, Show-1, VideoCrafter1, [Stable Video Diffusion](https://arxiv.org/abs/2311.15127) and Pika all arrived within the year, and the open ones were almost all built the same way: take Stable Diffusion, add a temporal convolution and a temporal attention beside each spatial layer of the U-Net as in Make-A-Video, with some keeping only the attention and some freezing the image weights. The VAE stayed frozen and ran on each frame separately, so the latent was a stack of image latents with no compression in time; Video LDM, and later Stable Video Diffusion, fine-tuned the decoder with temporal layers to reduce flicker. The token camp shrank to a few groups, mostly at Google, with MAGVIT and VideoPoet.

### Emu Video: factorized video generation

In September 2023, Meta released [Emu](https://arxiv.org/abs/2309.15807), a 2.8B latent diffusion U-Net for text-to-image trained on 1.1B image-text pairs. Its contribution was quality-tuning: a pool of billions of images was cut by automatic filters to 200K, by generalist annotators to 20K, and by specialists judging photography principles to 2,000. Fine-tuning on those 2,000 images, with hand-written captions, pulled the outputs to the high-aesthetic end of what the model could already generate without narrowing what it could depict: 82.9% of raters preferred the tuned model for visual appeal, with no loss in text faithfulness.

[Emu Video](https://emu-video.metademolab.com/), released in November 2023, built on Emu and factorized text-to-video into two steps: Emu generated an image from the prompt, then a video model generated the frames from the image and the prompt. The video model was Emu's U-Net inflated as before, with the spatial parameters from Emu frozen to preserve its image quality and only the 1.7B new temporal parameters trained. The image entered through the input: three tensors were concatenated channel-wise, the noised video latent, the image latent zero-padded to the length of the video as its first frame, and a binary mask marking that frame as given. The video model generated 16 frames at 4 fps, four seconds at 512x512. A second model with the same architecture, initialized from the first and again trained only in its temporal layers, interpolated to 16 fps: the generated frames were placed in the longer sequence with the gaps zeroed and a mask marking the real ones. There was no cascade of super-resolution models. In human evaluation, Emu Video was preferred over prior systems 91.8% of the time on quality and 86.6% on text faithfulness on average (Figure 3).

<figure id="fig-3" style="justify-content:center">
  <img style="width:90%" src="/images/blog/five-years-video-generation/emu-video-winrates.svg" alt="Bar chart: share of pairs where raters preferred Emu Video against nine systems, on quality and on text faithfulness; every bar above 50%">
  <figcaption><strong>Figure 3.</strong> Pairwise human evaluation against nine systems (Figure 2 of the paper).</figcaption>
</figure>

The largest effect in the Emu Video ablations was the noise schedule. In the standard diffusion schedule the terminal step still carries a little signal, so during training the model learns to rely on it, and at sampling time, when the input is pure noise, it falls back towards the average of its training data. [Lin and colleagues](https://arxiv.org/abs/2305.08891) found this flaw in image generation and proposed the fix: rescale the schedule so the terminal signal is exactly zero, predict the velocity instead of the noise, and start sampling from the terminal step. Emu Video adopted the fix and found it to be critical for high-resolution video. In the ablation, zero terminal signal was preferred 96.8% of the time on quality and 88.3% on faithfulness.

## 2024: Sora, the four-minute mile

The two camps in video generation had each paired an objective with a backbone: discrete tokens with a transformer, diffusion with a U-Net. The pairing was a habit, not a requirement. Nothing in diffusion needs a U-Net, and, in my experience, the U-Net is a painful backbone: a hand-designed stack of resolution-specific blocks and skip connections that scales unpredictably and turns messy whenever a new feature is added. Several papers tried diffusion with a plain transformer, GenViT and U-ViT among them, but [DiT](https://arxiv.org/abs/2212.09748) was the one the field adopted. DiT was done by Bill Peebles during an internship at FAIR with Saining Xie, it showed a diffusion transformer scaling cleanly to state of the art on class-conditional image generation on ImageNet. Peebles joined OpenAI in 2023 and co-led Sora. Video diffusion transformers followed within a year: [VDT](https://arxiv.org/abs/2305.13311) in May 2023, W.A.L.T in December 2023 and [Latte](https://arxiv.org/abs/2401.03048) in January 2024.

### Sora

On February 15, 2024, OpenAI showed [Sora](https://openai.com/index/video-generation-models-as-world-simulators/): videos up to a minute long at 1080p, with coherent camera motion, objects that persisted through occlusion, and several shots in one clip. The community was stunned. Three months earlier, the best models generated about four seconds at around 512p, and few had expected this jump so soon. Sora reset the bar for the field overnight.

The recipe had five ingredients:

- **Spacetime latent patches.** A VAE compresses the video in space and time, and each patch of the latent is a token. Most 2023 models had used an image VAE per frame; [LVDM](https://arxiv.org/abs/2211.13221) and [W.A.L.T](https://arxiv.org/abs/2312.06662) were among the few with temporal compression.
- **A diffusion transformer.** DiT had already shown it scales cleanly for images, and it is a simpler and more scalable backbone than a U-Net.
- **Native size and simple recipe.** Train at the original resolution, duration and aspect ratio, with no cropping, and likely no cascade. Center cropping had been the default since the ImageNet classification days; Sora dropped it. It also trained on images and videos jointly, rather than in the image-then-video stages of most prior work.
- **Dense captions.** Re-caption every training video with a descriptive captioner, and have an LLM expand user prompts to match, DALL-E 3’s trick applied to video. Most 2023 models had used the stock captions of WebVid-10M; Stable Video Diffusion was among the few that re-captioned their videos, with image and video captioners and an LLM to merge their outputs.
- **Scale.** Neither the model size nor the dataset size was disclosed. The lesson I took from Sora is to do the simplest thing possible, then focus on scaling the model and the data.

Sora was the four-minute mile. Once the field saw it was possible, everyone ran it within a year. Table 2 lists the models that followed in 2024 and 2025 and disclosed their architecture. Veo and Veo 2, Kling, Gen-3, Luma and Hailuo published no details, but Kling and Luma described theirs as transformers and the rest are reported to be. The rows still differ in plenty of details: the temporal compression, whether the 2x2 patch sits in the VAE or the transformer, the text encoders, the attention layout, diffusion or flow matching. But these are choices within one design. The backbone question was settled.

<figure id="tab-2" markdown="1">

| Model | Date | Latent (H x W x T) | Backbone | Objective |
| --- | --- | --- | --- | --- |
| [Sora](https://openai.com/index/video-generation-models-as-world-simulators/) | Feb 2024 | VAE, not disclosed | Transformer | Diffusion |
| [CogVideoX](https://arxiv.org/abs/2408.06072) | Aug 2024 | VAE, 8x8x4 | Transformer | Diffusion |
| [Movie Gen](https://arxiv.org/abs/2410.13720) | Oct 2024 | VAE, 8x8x8 | Transformer, 30B | Flow matching |
| [HunyuanVideo](https://arxiv.org/abs/2412.03603) | Dec 2024 | VAE, 8x8x4 | Transformer, 13B | Flow matching |
| [Step-Video-T2V](https://arxiv.org/abs/2502.10248) | Feb 2025 | VAE, 16x16x8 | Transformer, 30B | Flow matching |
| [Wan 2.1](https://arxiv.org/abs/2503.20314) | Feb 2025 | VAE, 8x8x4 | Transformer, 14B | Flow matching |
| [Seedance 1.0](https://arxiv.org/abs/2506.09113) | Jun 2025 | VAE, 16x16x4 | Transformer | Flow matching |

<figcaption><strong>Table 2.</strong> Frontier video models after Sora. Every one with a disclosed design is a transformer over a spacetime latent, trained with diffusion or flow matching.</figcaption>
</figure>

### Movie Gen

[Movie Gen](https://arxiv.org/abs/2410.13720), which we released in October 2024, was close to the Sora recipe with the numbers filled in (Figure 4). A temporal autoencoder compressed 8x in height, width and time; a 30B transformer built on the Llama 3 block, with cross-attention to text and bidirectional attention, was trained with flow matching; a rewriter expanded prompts into the long caption style the model was trained on. It was not Sora exactly. Training was still stage-wise, from images at 256p to video at 768p and then a fine-tune on a small hand-picked set of cinematic clips, and a separate 7B model upsampled the output to 1080p. Around the video model sat three more: Movie Gen Audio added sound to a finished clip, Movie Gen Edit edited a video from an instruction, and a personalized variant generated a specific person from a reference image. For evaluation we curated and released Movie Gen Video Bench, 1,003 prompts covering a range of concepts and motion types, rated by human annotators (Table 3). Movie Gen beat Gen-3 and Luma by wide margins, was level with Kling 1.5, and was ahead of Sora in both quality and faithfulness. Sora had no API, so that comparison set the best of five Movie Gen generations per prompt against Sora's published samples. Eight months after Sora, a published recipe had caught up with the closed systems, and Kling 1.5 was on par with it.

<figure id="fig-4">
  <img src="/images/blog/five-years-video-generation/movie-gen.svg" alt="Movie Gen architecture: prompt rewriter and three text encoders feeding a 30B transformer through cross-attention; temporal autoencoder, patchify, transformer, decoder and 7B upsampler">
  <figcaption><strong>Figure 4.</strong> Movie Gen. Every ingredient of the Sora recipe with the numbers filled in.</figcaption>
</figure>

<figure id="tab-3" markdown="1">

| Net win rate of Movie Gen | vs. Runway Gen-3 | vs. Luma | vs. Sora | vs. Kling 1.5 |
| --- | --- | --- | --- | --- |
| Overall quality | +35.0 | +60.6 | +8.2 | +3.9 |
| Text alignment | +10.5 | +12.2 | +17.7 | -2.0 |

<figcaption><strong>Table 3.</strong> Movie Gen Video against prior systems on our 1,003-prompt Movie Gen Video Bench (Table 6 of the paper). Net win rate is wins minus losses in %, so zero is a tie; the paper treats anything within about 5 points on quality as on par.</figcaption>
</figure>

## The hinge: it was the data

If everyone has the same architecture and a similar recipe, what decides who wins?

Step back to 2012. The deep learning boom took three ingredients that happened to line up.

- **Compute.** AlexNet trained on two consumer GTX 580 cards, once CUDA had made the GPU programmable.
- **Algorithm.** A convolutional network Yann LeCun had in 1989, made deep and fast with ReLU, dropout and GPUs.
- **Data.** ImageNet, presented in 2009 and grown to 14 million images, which drew little attention until AlexNet’s 15.3% top-5 error against 26.2% for the runner-up.

Of the three, data is the one we talk about the least, and often the one that decides the result the most. Most research holds the dataset and the evaluation fixed and varies the architecture. The scaling era reversed that: once every lab runs the same transformer, the data is often what differs most between models. This is especially true for video generation. It comes down to two ingredients, where the videos come from and how they are captioned. Table 4 shows the data recipes of the three models. Make-A-Video trained on WebVid-10M with the text thrown away, plus a 10M-clip sample of HD-VILA for the super-resolution model, and most 2023 models then used WebVid-10M with its stock captions. Emu Video used 34M licensed clips with the captions they came with. Movie Gen built a pre-training pipeline of filtering and balancing steps for the videos, and a Llama 3 video model to write a caption for every clip. Figure 5 shows the data curation funnel, with less than 1% of the data remaining after all the filtering and balancing steps.

<figure id="tab-4" markdown="1">

|  | Make-A-Video, 2022 | Emu Video, 2023 | Movie Gen, 2024 |
| --- | --- | --- | --- |
| Images | 2.3B web text-image pairs, a filtered LAION subset | 1.1B licensed image-text pairs, through Emu | About 1B image-text pairs, trained jointly with the video |
| Video | WebVid-10M, with the text deliberately discarded | 34M licensed video-text pairs, 5 to 60 s, unfiltered | About 100M clips, 4 to 16 s, single shot, through three filter stages |
| Captions | None | The stock captions that came with the clips | A Llama 3-based video captioner, plus a camera motion classifier |
| Fine-tune | None | About 1.6K high-motion clips | A small hand-picked set of cinematic clips, captions rewritten by annotators |

<figcaption><strong>Table 4.</strong> The data behind Make-A-Video, Emu Video and Movie Gen.</figcaption>
</figure>

<figure id="fig-5">
  <img src="/images/blog/five-years-video-generation/curation-funnel.svg" alt="Bar chart on a log scale: share of the raw video pool left after each of eleven filters, from 100% to 0.94%">
  <figcaption><strong>Figure 5.</strong> Movie Gen’s curation funnel at its strictest thresholds, the ones used for the high-resolution set (Table 39 of the paper). Each bar is what is left after one more filter.</figcaption>
</figure>

### Why the caption matters

The lesson that made captions a first-class ingredient came from images. [DALL-E 3](https://cdn.openai.com/papers/dall-e-3.pdf), in September 2023, re-captioned its whole corpus with a trained captioner and trained on captions that were 95% synthetic; it followed the long DrawBench prompts 81% of the time, against 52% for DALL-E 2, as judged by GPT-4V. Video models before 2024 mostly used the stock caption that came with each video, and training sampled a clip of a few seconds from it, which the caption may not describe. For text-to-video generation, the caption is the only channel the model learns to listen to: if no caption mentions camera motion, no prompt can control the camera movement precisely. Video understanding models in 2024 were poor at describing camera motion, so for Movie Gen we trained a classifier for 16 camera moves and prefixed the label to every caption. Dense captions turn the prompt into a control surface, and the prompt rewriter is the price: a model trained on long captions is out of distribution on a short prompt, so an LLM expands the user's prompt first at inference. Since Sora, dense captions and a prompt rewriter are the standard.

## 2025: audio and controllability

With the backbone settled, two things happened to video generation in 2025. First, the silent era started to end: once visual quality cleared the bar, audio came in as a second modality, generated together with the pixels. Second, the prompt stopped being the only input: reference images, sketches, camera paths, motion and audio all became conditions the model accepts, and editing became a native capability of the same model.

### The end of silent video

Sound for video is an old problem. Predicting the sound of a silent clip goes back at least to 2016. On the modern stack, text-to-audio came first: AudioGen in late 2022 with tokens, then AudioLDM and Make-An-Audio with latent diffusion in January 2023. Video-to-audio followed on the same stack, spectrogram latents and a vocoder with the video added as a condition: Diff-Foley in 2023, then FoleyCrafter, Movie Gen Audio and MMAudio in 2024. All of them run on a finished clip, and that has a fundamental limit: audio added after the fact cannot change the lip movement, so synchronized on-screen speech is out of reach. Joint generation of video and audio did exist, MM-Diffusion in 2022 and CoDi in 2023, but at small scale, on narrow data and without speech.

[Veo 3](https://deepmind.google/models/veo/), announced at Google I/O on May 20, 2025, scaled that idea up: one model generates the pixels and the waveform together, so dialogue is lip-synced and footsteps land on the frames where the feet touch the ground. It was the second Sora moment: audio became part of what a video model is expected to generate, and the field followed within seven months. Grok Imagine in August, Wan 2.5 and [Sora 2](https://openai.com/index/sora-2/) in late September, the open models Ovi and LTX-2 in October, Kling 2.6 and Seedance 1.5 Pro in December. By the end of 2025 joint audio and video was the norm for new text-to-video models.

Audio also complicated the data pipelines. Curation now has to filter on audio quality and on audio-visual alignment in addition to the visuals. The caption model has to describe the sound and how it lines up with the video, not just what is on screen.

### Controllability

Text alone cannot describe every visual detail we want, so the inputs have multiplied: reference images for a person, object, scene or style; a sketch or scribble that fixes layout or motion paths; an explicit camera trajectory; motion transferred from a video; audio; even 3D conditions. Research on each of these goes back years, but 2025 was when they became standard product features. Reference images led. [Runway Gen-4 References](https://runwayml.com/research/introducing-runway-gen-4) came in April. Sora 2 cameos in September took a short clip of you and put you, with your voice, into any scene, alone or with friends who had shared their cameos; the app passed a million downloads in under five days while invite-only and iOS-only, a pace OpenAI said beat ChatGPT’s launch. [Veo 3.1 Ingredients to Video](https://blog.google/technology/ai/veo-updates-flow/) in October took multiple reference images for character, object and style, and [Kling O1](https://www.eweek.com/news/china-kuaishou-kling-o1/) in December unified generation and editing from mixed references. Video editing was the other category to take off, with [Wan 2.1 VACE](https://arxiv.org/abs/2503.07598) open-sourced in May and [Runway Aleph](https://runwayml.com/research/introducing-runway-aleph) released in July.

Under all of these sits the same data problem: every new condition needs training pairs that contain it, and those pairs rarely exist in the wild, so they have to be curated. I spent much of 2025 on a native video editing model, and most of that time went to data curation and captioning.

## 2026: the divergence

In 2026, video generation diverged into three lanes (Figure 6). The video product line kept shipping, with longer clips, native audio and more controllability. OpenAI and Anthropic used code to generate video, where a coding model writes the code that renders the video, in Blender, Unreal or a Three.js page in the browser, instead of generating the pixels. And the same video models were repositioned as world models for physical AI.

<figure id="fig-6">
  <img src="/images/blog/five-years-video-generation/lanes-2026.svg" alt="One line for 2022 to 2025 diverges in 2026 into three lanes on a month axis: code generates video, video products keep shipping, and video as world model.">
  <figcaption><strong>Figure 6.</strong> 2026, the divergence. One line diverges into three lanes: coding models that generate video by writing the code that renders it (top), the video product line with launches above the axis and exits below (middle), and video models repositioned as world models for physical AI (bottom). Dates are from the companies’ own posts or press reports.</figcaption>
</figure>

The product lane never stopped. Gemini Omni Flash, Seedance 2.5, MiniMax H3 with open weights, Wan 3.0, Kling 4.0 and Muse Video 2 all shipped with native audio as the baseline, and Google’s Flow agent plans, generates and scores the shots of a minute-long video, with active research on models that generate longer videos in one pass. The lane also had exits: OpenAI [shut Sora 2 down](https://www.nbcnews.com/tech/tech-news/openai-shuttering-sora-video-generating-service-rcna264989) and xAI [cut the Grok Imagine team](https://techstartups.com/2026/11/13/spacex-lays-off-60-grok-imagine-employees-as-elon-musk-shifts-focus-to-ai-coding-and-agents/). Video generation has started to change filmmaking. [The Cully Hill Boys](https://x.com/higgsfield_ai/status/2086868392510963820), from Higgsfield, is a 110-minute feature made with Seedance for two million dollars, about half of it on compute, by 28 people in four weeks, with four real stars who licensed their likenesses and never filmed a scene. The appeal for filmmaking is simple: generation is far cheaper and faster to iterate on than a shoot, and a director can generate many takes of a shot and keep the best one.

The code lane drew the most attention at the end of the year, with GPT-6.3 Astra [generating its own launch video](https://x.com/OpenAIDevs/status/2131467777986945381) and [Claude Opus 5.6](https://x.com/anthropicai/status/2135097431272693850) producing the same kind of work, and what struck me most is how well structured those videos are. Does this mean the end of diffusion video models? My answer is no; each side has a clear trade. Code gives exact control: geometry, text, timing and camera are specified rather than sampled, every frame is consistent by construction, the result is easily editable, and a renderer like Blender or Unreal has a physics engine the video model can only imitate. Diffusion gives photorealism and natural motion, faces, fabric and light that are hard to build from assets and simulation. More importantly, what diffusion generates in seconds can take code hours to produce. But diffusion models are learned from data and sampled, so they may still fail where the structure has to be exact and is hard to describe in language: a chart or a dashboard, an object that has to come back unchanged after occlusion, motion that stays coherent over a long clip. An analogy from language models: a model that writes working code can still miscount the r’s in “strawberry” when asked directly, while one line of code counts them exactly. I expect the two to coexist until code can produce a realistic Will Smith eating spaghetti in reasonable time with no reference footage, and the interesting work is in combining them. Two recent examples: Brian Chao’s [How Much Should an LLM Draw?](https://bchao1.github.io/blog/how-much-should-an-llm-draw/) asks not whether but how much of an image a model should draw in code, and its answer is whatever is procedural, leaving the stochastic rest to diffusion. [Latent Space Programming](https://latent-space-programming.github.io/), from Carnegie Mellon on December 29, has Astra write programs that steer the internal states of the open-weight MiniMax H3 directly, with no training. If 2024 was the year the field converged on one architecture, 2027 may be the year it learns to use two.

The third lane is video generation as world modeling, and it drew companies from both directions: video generation companies starting robotics efforts, such as [Runway](https://runway.com/research/introducing-praxis-1) and [Luma](https://lumalabs.ai/news/luma-open-physical-ai-lab), and robotics companies building video-action models as the policy, such as [Rhoda AI](https://rhoda.ai/research/direct-video-action) and [Dyna Robotics](https://www.robotics247.com/article/dyna-robotics-unveils-dyna-2-world-action-model), alongside [Genie 4](https://techcrunch.com/2026/10/27/googles-genie-4-world-model-adds-audio-more-realistic-worlds-and-real-time-steering/) as an interactive world model and World Labs’ [Atlas](https://worldlabs.ai/blog/atlas), which generates new views of a scene from a camera path and reconstructs them in 3D. I am wary of the term “world model”: it is ambiguous, much of the argument is about the definition itself, and it is clearer to say what a model takes as input and produces as output. For robotics, video generation enters a policy in two ways. As an auxiliary loss, the policy predicts future video during training and never renders it at inference, which is how [π1](https://www.pi.website/blog/pi1) uses it. As a simulator, the model imagines how the scene will change and an inverse-dynamics model reads the actions off the frames, which is Rhoda AI’s approach. The second depends on the video model following physics and preserving structure, which, as the previous paragraph argued, diffusion does not always do. That may be another place where coding models can help.

I feel fortunate to have been part of this journey and to have contributed to it. Of everything video generation taught me, the lesson I most want to bring to robotics is to focus more on data, which is an even bigger problem there.
