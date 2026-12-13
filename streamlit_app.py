import os
import numpy as np
import pandas as pd
import streamlit as st
import torch, torch.nn as nn, torchvision
import torchvision.transforms as T
from PIL import Image

CLASSES = """apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus
butterfly camel can castle caterpillar cattle chair chimpanzee clock cloud cockroach couch crab
crocodile cup dinosaur dolphin elephant flatfish forest fox girl hamster house kangaroo keyboard
lamp lawn_mower leopard lion lizard lobster man maple_tree motorcycle mountain mouse mushroom
oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree plain plate poppy porcupine
possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper snail snake spider
squirrel streetcar sunflower sweet_pepper table tank telephone television tiger tractor train trout
tulip turtle wardrobe whale willow_tree wolf woman worm""".split()

@st.cache_resource
def load_model(path="model.pt"):
    m = torchvision.models.resnet18(num_classes=100)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()

prep = T.Compose([T.Resize(32), T.CenterCrop(32), T.ToTensor(),
                  T.Normalize([0.5071, 0.4865, 0.4409], [0.2673, 0.2564, 0.2762])])

st.set_page_config(page_title="Long-Tailed Image Classifier", page_icon="🔎", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
h1,h2,h3,p,label {font-family:'Sora',sans-serif;}
.block-container {max-width:1080px; padding-top:3rem;}
.hero {background:linear-gradient(135deg,#0f2338,#1d4468); border-radius:18px; padding:32px; margin-bottom:20px;}
.hero h1 {color:#fff; font-size:2rem; margin:0; padding:0;}
.hero p {color:#c9d8e8; margin:8px 0 0;}
.tail {display:flex; align-items:flex-end; gap:1px; height:48px; margin-top:20px;}
.tail i {flex:1; background:#f2b134; border-radius:2px 2px 0 0;}
[data-testid="stMetric"] {border:1px solid #8883; border-top:4px solid #f2b134; border-radius:12px; padding:14px;}
[data-testid="stImage"] img {border-radius:10px;}
</style>""", unsafe_allow_html=True)

counts = [int(500 * 0.01 ** (c / 99)) for c in range(100)]  # training images per class
bars = "".join(f'<i style="height:{n / 5}%"></i>' for n in counts)
st.markdown(f'<div class="hero"><h1>Long-Tailed Image Classifier</h1>'
            f'<p>ResNet-18 on CIFAR-100: from 500 down to 5 training images per class.</p>'
            f'<div class="tail">{bars}</div></div>', unsafe_allow_html=True)

nice = lambda i: CLASSES[i].replace("_", " ").title()

def gradcam(m, img):
    small = img.resize((32, 32)) if img.width == img.height else T.CenterCrop(32)(T.Resize(32)(img))
    x = prep(img).unsqueeze(0)
    a = m.layer4(m.layer3(m.layer2(m.layer1(m.relu(m.bn1(m.conv1(x)))))))
    z = m.fc(m.avgpool(a).flatten(1))
    g = torch.autograd.grad(z[0, int(z.argmax())], a)[0]
    cam = (g.mean((2, 3), keepdim=True) * a).sum(1)[0].relu().detach()
    cam = (cam / (cam.max() + 1e-8)).numpy()
    heat = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR)) / 255
    base = np.array(small.resize((256, 256))).astype(float)
    alpha = 0.6 * heat[..., None]
    return (base * (1 - alpha) + np.array([255, 40, 0]) * alpha).astype(np.uint8), z.softmax(1)[0].detach()

def top5(prob):
    for p, i in zip(*prob.topk(5)):
        st.progress(float(p), text=f"{nice(int(i))}  {100 * float(p):.1f}%")

file = st.file_uploader("Upload a clear photo with one object in the middle", type=["jpg", "jpeg", "png"])
t1, t2, t3, t4 = st.tabs(["Prediction", "Baseline vs improved", "Results", "About"])
if file:
    img = Image.open(file).convert("RGB")
    heat, prob = gradcam(load_model(), img)
    best = int(prob.argmax())
    with t1:
        a, b, c = st.columns(3)
        a.metric("Prediction", nice(best))
        b.metric("Confidence", f"{100 * float(prob[best]):.1f}%")
        c.metric("Training images", counts[best],
                 "Many-shot" if best < 33 else "Medium-shot" if best < 67 else "Few-shot", delta_color="off")
        x, y, z = st.columns(3)
        x.image(img, caption="Input", use_container_width=True)
        y.image(heat, caption="Attention (Grad-CAM)", use_container_width=True)
        with z:
            top5(prob)
    with t2:
        if os.path.exists("baseline.pt"):
            left, right = st.columns(2)
            with left:
                st.subheader("Cross-Entropy")
                top5(gradcam(load_model("baseline.pt"), img)[1])
            with right:
                st.subheader("Balanced Softmax")
                top5(prob)
        else:
            st.info("Add baseline.pt to enable the comparison.")
else:
    t1.info("Upload an image to see the prediction.")
    t2.info("Upload an image to compare the two models.")
with t3:
    if os.path.exists("results.csv"):
        st.dataframe(pd.read_csv("results.csv"), use_container_width=True, hide_index=True)
    else:
        st.info("Add results.csv to show the experiment results.")
with t4:
    st.write("Methods: Cross-Entropy, Focal, Class-Balanced, Balanced Softmax and two-stage cRT.")
    st.write("The model only knows these classes: " + ", ".join(c.replace("_", " ") for c in CLASSES))
