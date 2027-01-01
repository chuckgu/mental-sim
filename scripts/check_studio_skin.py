"""Check the cheek replay in Chromium, without a server, patient or GPU simulation.

Run with python -m scripts.check_studio_skin in the Studio browser test environment.
"""

import json
from pathlib import Path
import struct
import zlib

import numpy as np
from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parents[1] / "web"
APP = WEB / "studio/research"


def film(*, previous=False):
    """One fired shot after one withheld shot. Two pale pieces, only one stays shut."""
    head = dict(
        format="mental-sim.cheek-film/1",
        size_mm=16,
        beam_mm=7,
        epidermis_mm=0.08,
        layers_mm=[0.08, 1.2, 0.72],
        cut_mm=[8, 1.6],
        low_c=-40,
        step_c=0.75,
        white=320,
        burnt=0.5,
        round=0.5,
        vessels=[dict(mm=0.25, points=[[-2, -2, 0.3], [2, -2, 0.3]])],
        segments=[[0, 0, 2], [0, 2, 4]],
        scenes_s=[0, 1.32, 7.02],
        shots=[
            dict(lit_s=1, line=[[-3, 1], [5, 1]], ms=[0, 20, 100], walls_ms=[20, 100])
        ],
        trace=[
            dict(time_s=0.2, held=True, shot=dict(pulse_ms=6)),
            dict(
                time_s=1.4,
                wet=True,
                at_mm=[1, 1],
                given_j_cm2=12,
                shot=dict(pulse_ms=20, spray_ms=100, delay_ms=20),
            ),
        ],
        arrays=[],
    )
    angle = np.arange(8) * np.pi / 4
    rings = np.zeros((12, 8, 3), "<i2")
    rings[..., 0] = np.linspace(-2000, 2000, 12)[:, None]
    rings[..., 1] = -2000 + 130 * np.cos(angle)
    rings[..., 2] = 300 + 130 * np.sin(angle)
    tissue = np.ones((80, 200), "u1")
    tissue[:4] = 0
    tissue[65:] = 2
    tissue[8:16, 92:100] = 3
    heat = np.full((3, 80, 200), 96, "u1")
    heat[1, tissue == 3] = 187
    if not previous:
        head["scenes_s"].append(12)
        # Two states at the same time, immediately before and after refill.
        head["states_s"] = [0, 1.32, 2.02, 7.02, 7.02]
    pictures = np.full((len(head["scenes_s"]), 160, 160, 3), [60, 85, 160], "u1")
    pictures[:, 0, 0, 2] += np.arange(len(pictures), dtype="u1")
    count = len(head.get("states_s", head["scenes_s"]))
    burns = np.zeros((count, 16, 16), "u1")
    burns[1 if previous else 2 :, 3, 4:9] = [0, 64, 127, 128, 255]
    around = np.zeros((count, 2), "u1")
    around[1:] = [127, 128]
    pale = np.ones_like(around)
    pale[0] = 0
    pale[-1, 0] = 0
    arrays = dict(
        pictures=pictures,
        around=around,
        pale=pale,
        burnt=burns,
        pigment=np.full((160, 160), 20, "u1"),
        sights=np.array([]),
        heats=np.array([]),
        rings=rings,
        ring_segment=np.repeat(np.arange(2, dtype="<u2"), 6),
        tissue0=tissue,
        heat0=heat,
        cooked0=np.zeros_like(heat),
        walls0=np.full((2, 12, 8), 100, "u1"),
    )
    buf = bytearray()
    for name, a in arrays.items():
        head["arrays"].append([name, a.dtype.str, a.shape, len(buf)])
        buf.extend(a.tobytes())
        buf.extend(bytes(-len(buf) % 4))
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 4)
    return zlib.compress(struct.pack("<I", len(text)) + text + buf)


def check(page):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    files = {
        "skin.js": APP / "skin.js",
        "three.min.js": WEB / "v3/three.min.js",
        "pretendard.woff2": APP / "fonts/PretendardVariable.woff2",
        **{
            name + ".css": APP / (name + ".css")
            for name in ("frame", "research", "evaluation")
        },
    }
    data = film()

    def local(route):
        name = route.request.url.rsplit("/", 1)[-1]
        if name == "film":
            return route.fulfill(body=data, content_type="application/octet-stream")
        if name == "previous":
            return route.fulfill(
                body=film(previous=True), content_type="application/octet-stream"
            )
        if name == "page":
            return route.fulfill(
                body="<!doctype html><html lang=en><body>", content_type="text/html"
            )
        return route.fulfill(path=files[name])

    page.route("**/*", local)
    page.goto("http://studio.invalid/page")
    for name in ("research", "frame", "evaluation"):
        page.add_style_tag(url="/" + name + ".css")
    page.evaluate("""async () => {
      const {read, open} = await import('/skin.js');
      const film = window.film = await read('/film');
      const div = document.createElement('div');
      div.className = 'view pair';
      div.style.cssText = 'width:480px;height:420px';
      const c = div.appendChild(document.createElement('canvas'));
      document.body.append(div);
      const names = {epidermis:'Epidermis',dermis:'Dermis',fat:'Fat',coolant:'Coolant',vessel:'Vessel'};
      window.view = await open(c,names);
      view.load(film);
    }""")
    js = page.evaluate
    assert js("view.film === film && film.arrays.rings[0] === -2000")
    assert js(
        "film.arrays.ring_segment instanceof Uint16Array && !film.arrays.sights.length"
    )
    assert js("() => Array.from(view.u.photo.value.image.data.slice(0,3))") == [
        160,
        85,
        60,
    ]
    assert js("view.show(2,null,{playing:true,rate:1}) === undefined")
    assert js("view.u.wet.value === 0 && !view.beam.visible")
    js("view.show(5,{x:1.7,y:-1.3})")
    assert js("view.u.hand.value.toArray()") == [1.7, -1.3]
    assert js("""view.surface.material.transparent && !view.surface.material.depthWrite
              && view.surface.renderOrder>view.tubes.renderOrder""")
    assert js("view.guide.geometry.parameters.points[0].x") == 3.5
    assert js(
        "() => [...view.tags.get('key').children].slice(0,3).map(t=>t.innerText)"
    ) == [
        "Flowing",
        "Looks pale",
        "Closed",
    ]
    js("view.show(9.5)")
    assert js("view.u.wet.value > 0 && view.spray.visible && !view.beam.visible")
    js("view.show(9.99)")
    assert js("view.tags.get('clock').innerText") == "Just before"
    js("view.show(10.1)")
    assert js("view.beam.visible && view.u.cut.value===1")
    assert js("!view.spray.visible && view.u.hand.value.equals(view.u.spot.value)")
    js("view.show(10.2)")
    assert js("!view.beam.visible")
    assert "100 °C" in page.locator(".view").inner_text()
    canvas = page.locator("canvas")
    hot = canvas.screenshot()

    def states(k):
        return js(
            """k=>{
          view.show(k);
          const attr=view.tubes.geometry.attributes.state;
          return [attr.getY(0),attr.getY(attr.count-1)];
        }""",
            k,
        )

    assert states(13.19) == [0, 0]
    assert states(13.2) == [1, 2]
    assert states(20.19999) == [1, 2]
    assert "Burn" not in page.locator(".view").inner_text()
    assert states(20.2) == [1, 2]
    assert "Burn" in page.locator(".view").inner_text()
    assert js("view.burns.map(b => b.injury)") == [255, 128]
    assert "Burn area 2 mm²" in canvas.get_attribute("aria-description")
    assert js("view.tags.get('burn').textContent") == "Burn"
    assert js("view.u.photo.value.image.data[0]") == 161
    # At exactly the same time, compare the rendered top in five adjacent
    # square millimetres with the field set to zero and with it restored.
    # The ring, photo and the grain at each point are identical between draws.
    assert js("""() => {
      const t=view.u.burns.value, saved=t.image.data.slice(), gl=view.renderer.getContext();
      const w=gl.drawingBufferWidth, h=gl.drawingBufferHeight;
      const probe=x=>{
        const p=new view.T.Vector3(x,0,-4.5).project(view.camera);
        const pixel=new Uint8Array(4);
        gl.readPixels(Math.floor(w*(p.x+1)/2), Math.floor(h*(p.y+1)/2),
          1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        return pixel[2];
      };
      function blue(on){
        if(on) t.image.data.set(saved); else t.image.data.fill(0);
        t.needsUpdate=true;
        view.paint();
        return [-3.5,-2.5,-1.5,-.5,.5].map(probe);
      }
      const before=blue(false), after=blue(true);
      const [zero,quarter,half,over,full]=after.map((x,i)=>x-before[i]);
      return zero===0 && quarter>0 && half>quarter && full>half && over>quarter;
    }""")
    assert states(70.19) == [1, 2]
    assert states(70.2) == [0, 2]
    assert js("view.u.photo.value.image.data[0]") == 162
    assert states(120) == [0, 2]
    assert js("view.tags.get('clock').innerText") == "11 s later"
    assert js("view.u.photo.value.image.data[0]") == 163
    assert "Burn" in page.locator(".view").inner_text()
    assert hot != canvas.screenshot()
    js("view.show(10.2)")
    assert "Burn" not in page.locator(".view").inner_text()
    assert hot == canvas.screenshot()
    js("async () => {view.load(await (await import('/skin.js')).read('/previous'))}")
    assert states(13.19) == [0, 0]
    assert states(13.2) == [1, 2]
    assert "Burn" in page.locator(".view").inner_text()
    assert states(70.2) == [0, 2]
    js("view.load(film)")
    # A seek or a replacement must settle an outstanding promise and prevent
    # any scheduled draw of the old operation from overwriting the new view.
    assert js("""async () => {
      view.show(0);
      const job=view.show(11,null,{playing:true,rate:1});
      view.show(2);
      await job;
      return job instanceof Promise && !view.beam.visible && view.k===2;
    }""")
    # Returning from slow motion must not reveal the state at +320 ms
    # while the main clock is still at +100 ms.
    assert js("""async () => {
      view.show(9);
      const job=view.show(11,null,{playing:true,rate:10});
      await job;
      return job instanceof Promise && view.stateIndex===0 && view.sceneIndex===0;
    }""")
    js("view.show(12,null,{playing:true})")
    assert js("view.stateIndex===0 && view.sceneIndex===0")
    js("view.show(14,null,{playing:true})")
    assert js("view.stateIndex===1 && view.sceneIndex===1")
    # For a pulse exactly on a tick, don't spend the entire replay on
    # the first sample and skip the light when the clock advances.
    assert js("""async () => {
      view.show(9);
      const seen = [], draw = view.frame;
      view.frame=function (s,ms,...args) {
        seen.push(ms);
        draw.call(this,s,ms,...args);
      };
      await view.show(10,null,{playing:true,rate:3});
      const last = Math.max(...seen);
      await view.show(11,null,{playing:true,rate:3});
      view.frame=draw;
      return last===0 && seen.some(ms=>ms>0 && ms<20);
    }""")
    # A requested spray may never arrive. Exercise both the command trace
    # and the per-shot film header, including a later recorded start.
    assert js("""async () => {
      const head = structuredClone(film.head);
      const row = head.trace.at(-1), shot = head.shots[0];
      const wet = ms => {
        view.show(10 + ms/100);
        return view.u.wet.value;
      };
      row.shot.after_ms = 100;
      row.cooled = false;
      view.load({...film,head});
      if (wet(200) !== 0) return false;
      shot.after_ms = 35;
      shot.cooled = true;
      view.load({...film,head});
      // At 170 ms the first film still covers the smaller second spray.
      if (wet(175) !== 11.5 || Math.abs(wet(210) - 11.5/Math.sqrt(2)) > 1e-6) return false;
      if (wet(404) <= 0 || wet(405) !== 0) return false;
      row.wet = false;
      view.load({...film,head});
      if (wet(170) !== 0 || Math.abs(wet(187.5)-5.75)>1e-6) return false;
      // Absolute times on the skin clock override all requested values.
      shot.again_s = null;
      view.load({...film,head});
      if (wet(200) !== 0) return false;
      shot.again_s = [1.185,1.2025];
      view.load({...film,head});
      if (wet(184) !== 0 || wet(186) <= 0 || !view.spray.visible || Math.abs(wet(300)-5.75)>1e-6) return false;
      if (view.spray.visible) return false;
      if (wet(402) <= 0 || wet(402.5) !== 0) return false;
      view.show(11);
      const job = view.show(13,null,{playing:true,rate:2});
      await job;
      return job instanceof Promise && view.u.wet.value>0 && !view.beam.visible
          && view.sceneIndex===0 && view.stateIndex===0;
    }""")
    # The public player ends at the last command. This case burns only
    # in the referee's observation ten seconds after that command.
    js("""() => {
      const head = {...film.head, result: {time_s:2}, states_s:[0,1.32,12,12,12]};
      view.load({...film,head});
    }""")
    assert states(19.999) == [1, 2]
    assert "Burn" not in page.locator(".view").inner_text()
    assert states(20) == [0, 2]
    assert "Burn" in page.locator(".view").inner_text()
    assert js("view.u.photo.value.image.data[0]") == 163
    assert states(19) == [1, 2]
    assert "Burn" not in page.locator(".view").inner_text()
    js("view.load(film)")
    page.emulate_media(reduced_motion="reduce")
    assert js("""() => {
        view.show(0);
        const frames=[], draw=view.frame.bind(view);
        view.frame=(shot,ms,...args)=>{frames.push(ms); draw(shot,ms,...args)};
        const job=view.show(14,null,{playing:true,rate:1});
        view.frame=draw;
        return job===undefined && frames.length===1 && frames[0]===400
          && view.sceneIndex===1 && view.stateIndex===1;
    }""")
    check_panels(page)
    assert not errors, errors


def check_panels(page):
    """Two independent cameras, the labels of the real page and a late injury."""
    js = page.evaluate
    js("""async () => {
      const {open} = await import('/skin.js');
      const parent=view.canvas.parentNode;
      parent.style.width="360px"; parent.style.height="480px";
      document.body.style.display="flex";
      const next=document.createElement("div");
      next.className=parent.className;
      next.style.cssText=parent.style.cssText;
      document.body.append(next);
      document.documentElement.lang="ko";
      const other=window.other=await open(next.appendChild(document.createElement('canvas')),
        {epidermis:"표피",dermis:"진피",fat:"지방",vessel:"혈관",coolant:"냉각제"});
      // A neighbouring square was already burnt when the beam came on.
      const burnt=film.arrays.burnt.slice();
      for(let i=0;i<burnt.length;i+=256) burnt[i+5*16+11]=180;
      other.load({...film,arrays:{...film.arrays,burnt}});
      for(const v of [view,other]){
        const panel=v.canvas.parentNode;
        const mode=document.createElement("p");
        mode.className="mode";
        mode.textContent=v.en?"Not shown to the policy":"정책이 보지 못한 그림";
        panel.append(document.createElement('img'),mode);
        v.resize(); v.show(10.2);
      }
      await document.fonts.ready;
    }""")
    assert js("view.renderer !== other.renderer && view.burns.length===0")
    assert js("other.tags.get('burn').innerText") == "화상"
    assert js("other.tags.get('coolant').innerText") == "냉각제"
    assert js("view.tags.get('peak').innerText").startswith("Epidermis")
    # A semi-transparent dark tag over pure white is the worst contrast
    # even if the entire skin is white or the light is at full strength.
    contrast = js("""() => {
      const rgb=s=>s.match(/[0-9.]+/g).map(Number);
      const lum=cs=>cs.slice(0,3).reduce((sum,value,i)=>{
        const v=value/255;
        return sum+[.2126,.7152,.0722][i]*(v<=.04045?v/12.92:((v+.055)/1.055)**2.4);
      },0);
      let least=Infinity;
      for(const theme of ["light","dark"]) {
        document.documentElement.dataset.theme=theme;
        for(const v of [view,other]) for(const k of [0,9.99,10.2,20.2,120]){
          v.show(k);
          const panel=v.canvas.parentNode, frame=panel.getBoundingClientRect();
          const boxes=[];
          for(const element of panel.querySelectorAll(".tag:not([hidden]),.mode,img")){
            const r=element.getBoundingClientRect();
            if(r.left<frame.left||r.top<frame.top||r.right>frame.right||r.bottom>frame.bottom)
              throw Error("Clipped: "+element.textContent);
            for(const [name,b] of boxes) if(r.left<b.right && r.right>b.left &&
                r.top<b.bottom && r.bottom>b.top) throw Error(name+" covers "+element.textContent);
            boxes.push([element.textContent||"inset",r]);
            if(!element.classList.contains("tag"))continue;
            const style=getComputedStyle(element), bg=rgb(style.backgroundColor), alpha=bg[3]??1;
            const over=bg.map(x=>x*alpha+255*(1-alpha));
            least=Math.min(least,(lum(rgb(style.color))+.05)/(lum(over)+.05));
          }
        }
      }
      return least;
    }""")
    assert contrast >= 4.5, contrast
    print(
        f"360 × 480, both themes and languages, minimum tag contrast {contrast:.2f}:1"
    )
    # Hiding the right side frees that film without losing the left canvas.
    js("other.canvas.hidden=true")
    assert js("""() => {
        const m=other.renderer.info.memory;
        return !other.film && !m.geometries && !m.textures &&
          [...other.tags.values()].every(t=>t.hidden) && view.film===film;
    }""")
    page.emulate_media(reduced_motion="no-preference")
    assert js("""async () => {
      other.canvas.hidden=false;
      other.load(film);
      other.resize();
      const pending=other.show(11,null,{playing:true});
      other.canvas.parentNode.remove();
      await pending;
      const m=other.renderer.info.memory;
      return pending instanceof Promise && other.disposed && !m.geometries && !m.textures
        && !other.tags.size && !view.disposed && view.renderer.info.memory.textures>0;
    }""")
    js("window.dispatchEvent(new PageTransitionEvent('pagehide',{persisted:true}))")
    assert js("!view.film && !view.renderer.info.memory.textures")
    js("window.dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}))")
    assert js("view.film===film && view.k===120 && view.stateIndex===4")
    js("window.dispatchEvent(new PageTransitionEvent('pagehide'))")
    assert js("""view.disposed && !view.tags.size && !view.renderer.info.memory.textures &&
                 !view.renderer.info.memory.geometries && view.renderer.getContext().isContextLost()""")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
        )
        check(browser.new_page())
        browser.close()
    print("OK cheek film, cut, pulse, refill and reduced motion")
