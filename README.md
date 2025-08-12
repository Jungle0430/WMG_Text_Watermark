# README

## 环境配置
```bash
$ conda create -n wmg_wm python==3.12
$ conda activate wmg_wm
$ pip install requirements.txt
```

## 运行系统

1. `CUDA_VISIBLE_DEVICES=* python server.py` 启动服务端
2. `python client.py` 运行水印嵌入端
3. 使用浏览器访问`http://127.0.0.1:8510/`
4. `python detect.py` 运行水印提取端
5. 使用浏览器访问`http://127.0.0.1:8517/`

## WMG_Text_Watermark_Disreo

另一种水印方式，进入子文件夹后参考目录下的README即可
