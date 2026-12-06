"""2x2 detail sheet. python3 quad.py [--sil] <name> <a> <b> <c> <d>
--sil crops from the 12-up silhouette sheet instead of the rendered slots."""
import sys
from PIL import Image
args = sys.argv[1:]
sil = args[0] == '--sil'
if sil:
    args = args[1:]
name = args[0]
ids = [int(a) for a in args[1:5]]
O = '/workspace/twelve/out'
out = Image.new('RGB', (1920, 1080))
if sil:
    sheet = Image.open('%s/%s_silhouettes.jpg' % (O, name))
    for k, i in enumerate(ids):
        x, y = (i % 4) * 640, (i // 4) * 360
        out.paste(sheet.crop((x, y, x + 640, y + 360)).resize((960, 540), Image.LANCZOS), ((k % 2) * 960, (k // 2) * 540))
else:
    for k, i in enumerate(ids):
        out.paste(Image.open('%s/%s_%02d.png' % (O, name, i)).resize((960, 540), Image.LANCZOS), ((k % 2) * 960, (k // 2) * 540))
out.save('%s/%s_quad.jpg' % (O, name), quality=92)
print('wrote quad', name, ids)
