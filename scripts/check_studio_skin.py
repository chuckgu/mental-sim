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


def film():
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
        frozen=0.5,
        round=0.5,
        vessels=[dict(mm=0.25, points=[[-2, -2, 0.3], [2, -2, 0.3]])],
        segments=[[0, 0, 2], [0, 2, 4]],
        scenes_s=[0, 1.32, 7.02, 12],
        # Immediately before and after refill are two states of the same time.
        states_s=[0, 1.32, 2.02, 7.02, 7.02],
        shots=[
            dict(
                lit_s=1,
                line=[[-3, 1], [5, 1]],
                ms=[0, 20, 100],
                walls_ms=[20, 100],
                sprays_s=[[0.88, 0.98], [1.02, 1.05]],
                wet=[[-60, 4], [-20, 5], [0, 4], [20, 2], [50, 5], [160, 2], [257, 0]],
            )
        ],
        trace=[
            dict(time_s=0.2, held=True, shot=dict(pulse_ms=6)),
            dict(
                time_s=1.4,
                wet=True,
                at_mm=[1, 1],
                given_j_cm2=12,
                shot=dict(pulse_ms=20, spray_ms=100, delay_ms=20, after_ms=30),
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
    pictures = np.full((len(head["scenes_s"]), 160, 160, 3), [60, 85, 160], "u1")
    pictures[:, 0, 0, 2] += np.arange(len(pictures), dtype="u1")
    count = len(head["states_s"])
    burns = np.zeros((count, 16, 16), "u1")
    burns[2:, 3, 4:9] = [0, 64, 127, 128, 255]
    frozen = np.zeros_like(burns)
    frozen[1:, 5, 4:7] = [0, 127, 128]
    frozen[2:, 3, 8] = 255  # Same square as the largest burn.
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
        frozen=frozen,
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
    # The other column can grow after a film loads without changing the
    # timeline's width. The labels and drawing must still share coordinates.
    assert js("""async () => {
      const c = view.canvas, panel = c.parentNode;
      panel.style.height = "470px";
      await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
      const resized = c.clientHeight === 470 && view.height === 470 &&
        c.height === Math.floor(470 * view.renderer.getPixelRatio());
      panel.style.height = "420px";
      await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
      return resized && view.height === 420;
    }""")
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
    assert js("view.spray.visible && view.u.wet.value===2")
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
    assert "Frostbite" not in page.locator(".view").inner_text()
    assert states(13.2) == [1, 2]
    assert js("view.tags.get('frostbite').innerText") == "Frostbite"
    assert js("view.frozen.map(c=>c.injury)") == [128]
    assert "Frostbite area 1 mm²" in canvas.get_attribute("aria-description")
    assert states(20.19999) == [1, 2]
    assert "Burn" not in page.locator(".view").inner_text()
    assert states(20.2) == [1, 2]
    assert "Burn" in page.locator(".view").inner_text()
    assert js("view.burns.map(b => b.injury)") == [255, 128]
    assert "Burn area 2 mm²" in canvas.get_attribute("aria-description")
    assert "Frostbite area 2 mm²" in canvas.get_attribute("aria-description")
    assert js("view.frozen.map(c=>c.injury)") == [255, 128]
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
        t.image.data.fill(0);
        if(on)for(let i=0;i<saved.length;i+=4)t.image.data[i]=saved[i];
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
    check_injuries(page)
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
    check_sprays(page)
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


def check_injuries(page):
    """Read back the surface, including the same cell with both masks set."""
    result = page.evaluate("""() => {
      const masks = film.arrays;
      function pixels(hot, cold) {
        const burnt=masks.burnt.slice(), frozen=masks.frozen.slice();
        burnt.fill(0); frozen.fill(0);
        const index=2*256+3*16+8;
        burnt[index]=hot;
        frozen[index]=cold;
        view.load({...film,arrays:{...masks,burnt,frozen}});
        view.show(21);
        const gl=view.renderer.getContext(), w=gl.drawingBufferWidth, h=gl.drawingBufferHeight;
        const bytes=new Uint8Array(w*h*4);
        gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
        const sample=(x,y) => {
          const p=new view.T.Vector3(x,0,y).project(view.camera);
          const at=4*(w*Math.floor(h*(p.y+1)/2)+Math.floor(w*(p.x+1)/2));
          return [...bytes.slice(at,at+3)];
        };
        // The projected edge can run between two pixel centres.
        const edge=x=>Math.min(...[0,.02,.04,.06,.08].map(d=>
          sample(x ? 1-d : d,-4.24)[0]));
        return {
          marked:[view.burns.length,view.frozen.length],
          center:sample(.5,-4.5), corner:sample(.18,-4.18),
          left:edge(0), right:edge(1),
          outside:sample(1.5,-4.5),
        };
      }
      const samples=[pixels(0,0),pixels(0,127),pixels(0,128),pixels(255,0),pixels(255,128)];
      view.load(film);
      return samples;
    }""")
    plain, below, cold, hot, both = result
    assert below == plain
    assert cold["marked"] == [0, 1] and hot["marked"] == [1, 0]
    assert both["marked"] == [1, 1]
    assert cold["center"][2] > cold["center"][0] + 45
    assert both["center"][2] > both["center"][0] + 45
    assert cold["corner"] == plain["corner"]
    assert both["corner"] == hot["corner"] != plain["corner"]
    for pos in ("left", "right"):
        assert both[pos] == hot[pos] < cold[pos] - 40
    assert len({tuple(row["outside"]) for row in result}) == 1


def check_sprays(page):
    """Delivery and drying have different clocks. The request can be unfulfilled."""
    page.evaluate("""() => {
      const head=structuredClone(film.head), shot=head.shots[0];
      function trial(sprays_s,wet) {
        Object.assign(shot,{sprays_s,wet});
        view.load({...film,head});
      }
      function check(ms, radius, spray=false, beam=false) {
        view.show(10 + ms/100);
        const actual=[view.u.wet.value,view.spray.visible,view.beam.visible];
        if (Math.abs(radius-actual[0])>1e-6 || actual[1]!==spray || actual[2]!==beam)
          throw Error('at '+ms+' ms got '+actual+' expected '+[radius,spray,beam]);
      }
      // No spray was commanded, then the can ran out although both were commanded.
      const command=head.trace.at(-1).shot;
      command.spray_ms=command.after_ms=0;
      trial([],[]);
      check(-15,0);check(10,0,false,true);check(25,0);
      command.spray_ms=100;command.after_ms=50;
      trial([],[]);
      check(-50,0);check(5,0,false,true);check(45,0);
      // Only the pre-spray reached the skin. Its film dries before the pulse.
      trial([[.94,.96]],[[-50,2],[-40,3],[-10,0]]);
      check(-61,0);check(-60,0,true);check(-55,1,true);
      check(-40,3);check(-20,1);check(-10,0);check(0,0,false,true);check(25,0);
      // One spray entirely after the light, with no wet skin during the light.
      trial([[1.02,1.06]],[[40,4],[60,5],[190,0]]);
      check(15,0,false,true);check(19.999,0,false,true);
      check(20,0,true);check(30,2,true);check(60,5);check(125,2.5);check(191,0);
      // Both jets. The measured radius changes throughout the pulse.
      view.load(film);
      check(-120,0,true);check(-90,2,true);check(-20,5);
      check(0,4,false,true);check(10,3,false,true);
      check(20,2,true);check(35,3.5,true);check(50,5);check(105,3.5);
      check(160,2);check(257,0);check(300,0);
      // Split the clip at board updates including the middle of a pulse.
      // Compare endpoints and duration, independent of refresh rate.
      const saved=view.slow;
      function clips(ticks){
        const times=[];
        let duration=0;
        view.slow=function(parts){
          for (const {at,duration:ms} of parts) {
            duration+=ms;
            for (let i=0;i<=100;i++) times.push(at(i/100));
          }
        };
        view.show(8);
        for (const k of ticks)view.show(k,null,{playing:true});
        if (Math.abs(duration-2500)>1e-6 || times[0]!==-120 ||
            Math.abs(times.at(-1)-257)>1e-6 ||
            times.some((x,i)=>i && x<times[i-1]-1e-6) ||
            !times.some(x=>x>20 && x<50) || !times.some(x=>x>100 && x<257))
          throw Error('missing or repeated part of clip '+duration);
      }
      clips([13]);
      clips([9,10,10.1,10.2,10.4,11,12,13]);
      view.slow=saved;
      const job=view.show(14,null,{playing:true});
      if(job)throw Error("coolant played again after the surface dried");
    }""")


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
      const frozen=film.arrays.frozen.slice();
      for(let i=0;i<burnt.length;i+=256) {
        burnt[i+5*16+11]=180;
        frozen[i+5*16+11]=160;
      }
      other.load({...film,arrays:{...film.arrays,burnt,frozen}});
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
    assert js("other.tags.get('frostbite').innerText") == "냉동 손상"
    assert "냉동 손상 면적 1 mm²" in js("other.canvas.getAttribute('aria-description')")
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
    print("OK cheek film, sprays, drying, burn and frostbite, cut, pulse, refill and reduced motion")
