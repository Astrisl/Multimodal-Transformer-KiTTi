"""Bibliography of the thesis (DSTU 8302:2015 style). Keys are cited in the text as [@key].

Entries are written with all authors in front; ``REFERENCES`` holds them in the form the
standard asks for: up to four authors stay in front, and a work of five or more is described
under its title with the first three authors after a slash ("Title / A. Author, B. Author,
C. Author et al. Source").
"""

import re

ACCESSED = "дата звернення: 21.11.2026"

_ENTRIES = {
    "vaswani2017": "Vaswani A., Shazeer N., Parmar N., Uszkoreit J., Jones L., Gomez A. N., Kaiser Ł., Polosukhin I. Attention Is All You Need. Advances in Neural Information Processing Systems 30 (NIPS 2017). Long Beach, 2017. P. 5998–6008.",
    "bai2022transfusion": "Bai X., Hu Z., Zhu X., Huang Q., Chen Y., Fu H., Tai C.-L. TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). New Orleans, 2022. P. 1090–1099.",
    "liu2023bevfusion": "Liu Z., Tang H., Amini A., Yang X., Mao H., Rus D. L., Han S. BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation. IEEE International Conference on Robotics and Automation (ICRA). London, 2023. P. 2774–2781.",
    "feng2021": "Feng D., Haase-Schütz C., Rosenbaum L., Hertlein H., Gläser C., Timm F., Wiesbeck W., Dietmayer K. Deep Multi-Modal Object Detection and Semantic Segmentation for Autonomous Driving: Datasets, Methods, and Challenges. IEEE Transactions on Intelligent Transportation Systems. 2021. Vol. 22, No. 3. P. 1341–1360.",
    "geiger2012": "Geiger A., Lenz P., Urtasun R. Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Providence, 2012. P. 3354–3361.",
    "wang2019pseudolidar": "Wang Y., Chao W.-L., Garg D., Hariharan B., Campbell M., Weinberger K. Q. Pseudo-LiDAR from Visual Depth Estimation: Bridging the Gap in 3D Object Detection for Autonomous Driving. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Long Beach, 2019. P. 8445–8453.",
    "geiger2013": "Geiger A., Lenz P., Stiller C., Urtasun R. Vision Meets Robotics: The KITTI Dataset. The International Journal of Robotics Research. 2013. Vol. 32, No. 11. P. 1231–1237.",
    "qi2017pointnet": "Qi C. R., Su H., Mo K., Guibas L. J. PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Honolulu, 2017. P. 652–660.",
    "qi2017pointnetpp": "Qi C. R., Yi L., Su H., Guibas L. J. PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space. Advances in Neural Information Processing Systems 30 (NIPS 2017). Long Beach, 2017. P. 5099–5108.",
    "zhou2018voxelnet": "Zhou Y., Tuzel O. VoxelNet: End-to-End Learning for Point Cloud Based 3D Object Detection. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Salt Lake City, 2018. P. 4490–4499.",
    "yan2018second": "Yan Y., Mao Y., Li B. SECOND: Sparsely Embedded Convolutional Detection. Sensors. 2018. Vol. 18, No. 10. Article 3337.",
    "lang2019pointpillars": "Lang A. H., Vora S., Caesar H., Zhou L., Yang J., Beijbom O. PointPillars: Fast Encoders for Object Detection from Point Clouds. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Long Beach, 2019. P. 12697–12705.",
    "shi2019pointrcnn": "Shi S., Wang X., Li H. PointRCNN: 3D Object Proposal Generation and Detection from Point Cloud. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Long Beach, 2019. P. 770–779.",
    "zhao2021pointtransformer": "Zhao H., Jiang L., Jia J., Torr P. H. S., Koltun V. Point Transformer. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). Montreal, 2021. P. 16259–16268.",
    "guo2021pct": "Guo M.-H., Cai J.-X., Liu Z.-N., Mu T.-J., Martin R. R., Hu S.-M. PCT: Point Cloud Transformer. Computational Visual Media. 2021. Vol. 7, No. 2. P. 187–199.",
    "vora2020pointpainting": "Vora S., Lang A. H., Helou B., Beijbom O. PointPainting: Sequential Fusion for 3D Object Detection. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Seattle, 2020. P. 4604–4612.",
    "chen2017mv3d": "Chen X., Ma H., Wan J., Li B., Xia T. Multi-View 3D Object Detection Network for Autonomous Driving. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Honolulu, 2017. P. 1907–1915.",
    "ku2018avod": "Ku J., Mozifian M., Lee J., Harakeh A., Waslander S. L. Joint 3D Proposal Generation and Object Detection from View Aggregation. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). Madrid, 2018. P. 1–8.",
    "qi2018frustum": "Qi C. R., Liu W., Wu C., Su H., Guibas L. J. Frustum PointNets for 3D Object Detection from RGB-D Data. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Salt Lake City, 2018. P. 918–927.",
    "liang2022bevfusion": "Liang T., Xie H., Yu K., Xia Z., Lin Z., Wang Y., Tang T., Wang B., Tang Z. BEVFusion: A Simple and Robust LiDAR-Camera Fusion Framework. Advances in Neural Information Processing Systems 35 (NeurIPS 2022). New Orleans, 2022.",
    "prakash2021transfuser": "Prakash A., Chitta K., Geiger A. Multi-Modal Fusion Transformer for End-to-End Autonomous Driving. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2021. P. 7077–7087.",
    "neverova2016moddrop": "Neverova N., Wolf C., Taylor G., Nebout F. ModDrop: Adaptive Multi-Modal Gesture Recognition. IEEE Transactions on Pattern Analysis and Machine Intelligence. 2016. Vol. 38, No. 8. P. 1692–1706.",
    "xiong2020prenorm": "Xiong R., Yang Y., He D., Zheng K., Zheng S., Xing C., Zhang H., Lan Y., Wang L., Liu T.-Y. On Layer Normalization in the Transformer Architecture. Proceedings of the 37th International Conference on Machine Learning (ICML). 2020. PMLR. Vol. 119. P. 10524–10533.",
    "devlin2019bert": "Devlin J., Chang M.-W., Lee K., Toutanova K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL-HLT). Minneapolis, 2019. P. 4171–4186.",
    "dosovitskiy2021vit": "Dosovitskiy A., Beyer L., Kolesnikov A., Weissenborn D., Zhai X., Unterthiner T., Dehghani M., Minderer M., Heigold G., Gelly S., Uszkoreit J., Houlsby N. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. International Conference on Learning Representations (ICLR). 2021.",
    "nagrani2021bottlenecks": "Nagrani A., Yang S., Arnab A., Jansen A., Schmid C., Sun C. Attention Bottlenecks for Multimodal Fusion. Advances in Neural Information Processing Systems 34 (NeurIPS 2021). 2021.",
    "rabe2021memory": "Rabe M. N., Staats C. Self-attention Does Not Need O(n²) Memory. arXiv preprint. 2021. arXiv:2112.05682.",
    "dao2022flashattention": "Dao T., Fu D. Y., Ermon S., Rudra A., Ré C. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. Advances in Neural Information Processing Systems 35 (NeurIPS 2022). New Orleans, 2022.",
    "deng2009imagenet": "Deng J., Dong W., Socher R., Li L.-J., Li K., Fei-Fei L. ImageNet: A Large-Scale Hierarchical Image Database. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Miami, 2009. P. 248–255.",
    "he2016resnet": "He K., Zhang X., Ren S., Sun J. Deep Residual Learning for Image Recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Las Vegas, 2016. P. 770–778.",
    "caesar2020nuscenes": "Caesar H., Bankiti V., Lang A. H., Vora S., Liong V. E., Xu Q., Krishnan A., Pan Y., Baldan G., Beijbom O. nuScenes: A Multimodal Dataset for Autonomous Driving. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Seattle, 2020. P. 11621–11631.",
    "sun2020waymo": "Sun P., Kretzschmar H., Dotiwalla X., Chouard A., Patnaik V., Tsui P., Guo J., Zhou Y., Chai Y., Caine B., et al. Scalability in Perception for Autonomous Driving: Waymo Open Dataset. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Seattle, 2020. P. 2446–2454.",
    "cui2019classbalanced": "Cui Y., Jia M., Lin T.-Y., Song Y., Belongie S. Class-Balanced Loss Based on Effective Number of Samples. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Long Beach, 2019. P. 9268–9277.",
    "lin2017focal": "Lin T.-Y., Goyal P., Girshick R., He K., Dollár P. Focal Loss for Dense Object Detection. Proceedings of the IEEE International Conference on Computer Vision (ICCV). Venice, 2017. P. 2980–2988.",
    "paszke2019pytorch": "Paszke A., Gross S., Massa F., Lerer A., Bradbury J., Chanan G., et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems 32 (NeurIPS 2019). Vancouver, 2019. P. 8024–8035.",
    "onnxruntime": f"ONNX Runtime: cross-platform, high performance ML inferencing and training accelerator. URL: https://onnxruntime.ai ({ACCESSED}).",
    "tensorrt": f"NVIDIA TensorRT Documentation. URL: https://docs.nvidia.com/deeplearning/tensorrt/ ({ACCESSED}).",
    "macenski2022ros2": "Macenski S., Foote T., Gerkey B., Lalancette C., Woodall W. Robot Operating System 2: Design, Architecture, and Uses in the Wild. Science Robotics. 2022. Vol. 7, No. 66. Article eabm6074.",
    "xu2022fastlio2": "Xu W., Cai Y., He D., Lin J., Zhang F. FAST-LIO2: Fast Direct LiDAR-Inertial Odometry. IEEE Transactions on Robotics. 2022. Vol. 38, No. 4. P. 2053–2073.",
    "hendrycks2016gelu": "Hendrycks D., Gimpel K. Gaussian Error Linear Units (GELUs). arXiv preprint. 2016. arXiv:1606.08415.",
    "loshchilov2019adamw": "Loshchilov I., Hutter F. Decoupled Weight Decay Regularization. International Conference on Learning Representations (ICLR). New Orleans, 2019.",
    "smith2019superconvergence": "Smith L. N., Topin N. Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates. Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications. Proceedings of SPIE. 2019. Vol. 11006. Article 1100612.",
    "fischler1981ransac": "Fischler M. A., Bolles R. C. Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography. Communications of the ACM. 1981. Vol. 24, No. 6. P. 381–395.",
    "ester1996dbscan": "Ester M., Kriegel H.-P., Sander J., Xu X. A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. Proceedings of the 2nd International Conference on Knowledge Discovery and Data Mining (KDD-96). Portland, 1996. P. 226–231.",
}

_INITIALS = r"(?:[A-ZŁ]\.(?:-[A-Z]\.)?)(?: [A-ZŁ]\.(?:-[A-Z]\.)?)*"
_AUTHOR = re.compile(rf"([^\W\d][\w'’-]*(?: [^\W\d][\w'’-]*)?) ({_INITIALS})(?:, et al\.)?(?:, | )")


def _by_title(entry: str) -> str:
    """Moves five or more authors behind the title, keeping the first three."""
    authors, pos = [], 0
    while match := _AUTHOR.match(entry, pos):
        authors.append(f"{match.group(2)} {match.group(1)}")
        pos = match.end()
        if entry[match.end() - 2] != ",":
            break
    if len(authors) < 5 and "et al." not in entry[:pos]:
        return entry
    title, rest = entry[pos:].split(". ", 1)
    return f"{title} / {', '.join(authors[:3])} et al. {rest}"


REFERENCES = {key: _by_title(entry) for key, entry in _ENTRIES.items()}
