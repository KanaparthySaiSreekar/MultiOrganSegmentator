# Multi-Organ Segmentator

A web app that segments abdominal organs in a CT slice and colours each one.

> A student project for learning. Not a medical device, and not for diagnosis.

## How it works

1. Upload a CT slice in the web interface.
2. A TensorFlow model labels each pixel of the 256 × 256 image as background or one of ten structures: spleen, right kidney, left kidney, liver, gallbladder, stomach, aorta, inferior vena cava, portal vein or pancreas.
3. The result comes back as a colour overlay with a legend.
4. Optionally, Gemini writes a description of the segmented image. That text is generated and can be wrong.

## Stack

FastAPI, TensorFlow, OpenCV, Gemini API, React, TypeScript, Vite, Tailwind CSS.

## Run it

The trained model is not in the repository. Put your own Keras model at `service/utils/model.h5` first.

```bash
cd service
pip install -r requirement.txt
python server.py                # http://localhost:8000
```

```bash
cd ui
npm install
npm run dev                     # http://localhost:8080
```

For the descriptions, set `GEMINI_API_KEY` in the environment before starting the service. In development the web interface passes its requests on to port 8000.

## Related

The first version, with a Flask backend, is in [Multi_Organ_Segmentation_using_Transformers](https://github.com/KanaparthySaiSreekar/Multi_Organ_Segmentation_using_Transformers).
