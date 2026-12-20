# Attribution and scope

PRG-Fusion builds on [M²D-LIF](https://github.com/Zhao-Tian-yi/M2D-LIF) by Tianyi Zhao, Boyang Liu, Yanglei Gao, Yiming Sun, Maoxun Yuan and Xingxing Wei, *Rethinking Multi-modal Object Detection from the Perspective of Mono-Modality Feature Learning*, ICCV 2025. Please cite that work when using its detector.

The bundled detector derives from the [Ultralytics](https://github.com/ultralytics/ultralytics) codebase via M²D-LIF. The upstream Ultralytics AGPL-3.0 text is included in [LICENSE](LICENSE). The local detector fork includes paired inputs, oriented detection, fusion modules and training changes. PRG-Fusion adds the frozen-prior interface, evaluation protocols, transfer interfaces, and reproduction tools.

The upstream license text does not establish distribution rights for other projects, images, model checkpoints or datasets. Obtain data and base weights from their respective providers. ICAFusion, C2DFF-Net and RSDet are external projects. Their repositories and full detectors are not included.
