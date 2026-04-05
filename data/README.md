We used images and text from the following publicly available datasets:

1. MSCOCO 2017: We used the 2017 validation dataset with 5000 images, available at [coco2017](http://images.cocodataset.org/)


2. [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) 

3. wikiDO: There are multiple versions, we choose the images labeled id_verified, 5000 images in total, available at [wikiDO](https://huggingface.co/datasets/Pavankalyan/WikiDO/tree/main)

4. Urban1k: 1000 images in total, available at [urban1k](https://huggingface.co/datasets/Pavankalyan/Urban1k/tree/main)

**coco2017 text token length distribution：**
![MSCOCO](../images/coco.png)
**Flickr30k text token length distribution：**
![Flickr30k](../images/flickr.png)
**wikiDO text token length distribution：**
![wikiDO](../images/wiki.png)
**Urban text token length distribution：**
![Urban](../images/urban.png)

The format of these public datasets is not consistent, and in order for CdsCLIP to work across datasets, the data must be preprocessed. In these datasets, each image id corresponds to one or more description captions, and if an image corresponds to multiple captions, we uniformly keep only the longest one. Then we sorted the captors of each dataset in descending order by the number of characters. COCO chose captors with the rank of 100-600 in length, Flickr chose 15,000-16000, wikiDO chose 700-1200, and urban chose the 100 shortest ones. Rewriting this data with the fine-tuned model results in data that CdsCLIP can process directly. You can also directly use the processed data we provide.