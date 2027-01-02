"""Check the cheek replay in Chromium, without a server, patient or GPU simulation.

Run with python -m scripts.check_studio_skin in the Studio browser test environment.
"""

import argparse
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parents[1] / "web"
APP = WEB / "studio/research"


def example():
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
    return head, arrays


def zoom_film(*, offset=False):
    """A vessel crosses the plane at a right angle, exactly on a ring.

    Only the first and last bit of the ring cook. The last state reopens
    the cut even though the sample from the preceding shot is still clotted.
    """
    head, arrays = example()
    head["vessels"][0]["points"] = [[1, -1.1, 0.3], [1, 2.9, 0.3]]
    angle = np.arange(8) * np.pi / 4
    rings = arrays["rings"]
    rings[..., 0] = np.rint(1000 + 130 * np.sin(angle))
    rings[..., 1] = 1000 + (np.arange(12) - 5)[:, None] * 100
    rings[..., 2] = np.rint(300 - 130 * np.cos(angle))
    head["light_step"] = 40
    head["shots"][0]["where"] = dict(
        reflected=0.34, epidermis=0.2, dermis=0.24, vessels=0.14, fat=0.06, deeper=0.02
    )
    y, x = np.mgrid[:160, :200]
    z = (y + 0.5) * 0.01
    distance = np.hypot((x + 0.5) * 0.04 - 4, z - 0.3)
    tissue = np.ones_like(arrays["tissue0"], shape=x.shape)
    tissue[z < 0.07] = 0
    tissue[z > 1.28] = 2
    tissue[distance <= 0.135] = 4
    tissue[distance <= 0.125] = 3
    arrays["tissue0"] = tissue
    arrays["light0"] = np.where(x >= 100, 100, 0).astype("u1")
    arrays["cooked_walls0"] = np.full((2, len(rings)), 0x8001, "<u2")
    heat = arrays["heat0"] = np.full((3, *x.shape), 96, "u1")
    heat[:, :2] = 25  # −21.25 °C to 20 µm, third row exactly at the warm side
    heat[1, tissue == 3] = 187
    cooked = arrays["cooked0"] = np.zeros_like(heat)
    cooked[:, tissue == 1] = 255  # Dermis alone must not clot the blood.
    cooked[1, tissue == 3] = 3  # Just over one percentage point.
    cooked[2, tissue == 3] = 230
    # Same temperature on both sides after cooling. Only the right side
    # of the epidermis is cooked. Its appearance must survive cooling.
    heat[2, tissue == 0] = 96
    cooked[2, (tissue == 0) & (x >= 100)] = 255
    if offset:
        # Only the square on the selected line is injured.
        arrays["burnt"].fill(0)
        arrays["frozen"].fill(0)
    arrays["burnt"][2:, 9, 9] = 128
    arrays["frozen"][1:, 9, 9] = 128
    if offset:
        # A section 3 mm from the beam axis. The cold strip is narrow
        # enough to compare a frozen and an unfrozen part of one field.
        head["result"] = {"hurt_mm": [[1.5, 1.5]]}
        head["shots"][0].update(
            through="injury", injured_mm=[1.5], line=[[-3, 1.5], [5, 1.5]]
        )
        head["trace"][-1]["at_mm"] = [1, -1.5]
        heat[:, tissue == 0] = 96
        heat[1, :2, 112:] = 25
        frozen = arrays["frozen0"] = np.zeros_like(heat)
        frozen[1:, :2, 112:] = 255
    return pack(head, arrays)


def pack(head, arrays):
    buf = bytearray()
    for name, a in arrays.items():
        head["arrays"].append([name, a.dtype.str, a.shape, len(buf)])
        buf.extend(a.tobytes())
        buf.extend(bytes(-len(buf) % 4))
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 4)
    return zlib.compress(struct.pack("<I", len(text)) + text + buf)


def check(page, axe=None):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    files = {
        "skin.js": APP / "skin.js",
        "micro.js": APP / "micro.js",
        "three.min.js": WEB / "v3/three.min.js",
        "pretendard.woff2": APP / "fonts/PretendardVariable.woff2",
        **{
            name + ".css": APP / (name + ".css")
            for name in ("frame", "research", "evaluation")
        },
    }
    data = pack(*example())

    def local(route):
        name = route.request.url.rsplit("/", 1)[-1]
        if name == "film":
            return route.fulfill(body=data, content_type="application/octet-stream")
        if name in ("zoom", "offcentre"):
            return route.fulfill(
                body=zoom_film(offset=name == "offcentre"),
                content_type="application/octet-stream",
            )
        if name == "page":
            return route.fulfill(
                body="<!doctype html><html lang=en><title>Cheek zoom</title><body>",
                content_type="text/html",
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
    check_panels(page, axe)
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


def check_zoom(page, axe):
    """Check the camera, the thermal boundary and the literal azimuth bits."""
    js = page.evaluate
    js("""async () => {
      // The evaluation page's article styles also apply to nested details.
      document.body.classList.add("page");
      for(const player of [view,other]){
        player.canvas.parentNode.classList.add("double");
        player.resize();
      }
      const {read} = await import('/skin.js');
      const cut = window.cut = await read('/zoom');
      view.load(cut);
      other.load(cut);
      view.show(10);
    }""")
    # A normal tab stop, native buttons, both keyboards and the wheel.
    canvas = page.locator("canvas").first
    canvas.focus()
    page.keyboard.press("=")
    assert js("view.zoom.level===1 && !other.lens")
    assert js("view.camera.right-view.camera.left===4 && view.u.stretch.value===1")
    assert "Grid 40 × 10 µm" in canvas.get_attribute("aria-description")
    assert "Below −20 °C to 20 µm" in canvas.get_attribute("aria-description")
    assert "Flowing" in js("view.lens.node.innerText")
    assert js("view.lens.flags===null")
    assert js("""() => {
      const c=view.canvas;
      const e=new WheelEvent("wheel",{deltaY:-270,cancelable:true});
      return !c.dispatchEvent(e) && e.defaultPrevented && view.zoom.level===2;
    }""")
    assert js("view.lens.focus.ring===5 && view.lens.focus.seg===0")
    assert js("""() => {
        const a=view.u.radiance.value.image.data;
        // The stored light has a sharp step at column 100. The 3 by 3 means
        // just across it are 33 and 67 with a left/right split of 0 and 100.
        return view.u.fluence.value===255/40 && a[396]===0 && a[400]===100 &&
          a[397]===33 && a[401]===67 && cut.arrays.light0[99]===0 &&
          cut.arrays.light0[100]===100;
    }""")
    # At x + 140 µm the raster says dermis although the smooth wall and
    # lumen both intersect the cell. Check against an exhaustive search in
    # physical units, including positions where pixel distance disagrees.
    assert js("""() => {
      const {width:w,height:h,data:a}=view.u.nearestSample.value.image;
      const plane=w*h/5, types=cut.arrays.tissue0;
      const bins=[[103,29],[102,24],[98,17],[101,31],[0,0],[193,150]];
      for(let kind=0;kind<5;kind++){
        for(const [x,y] of bins){
          const i=4*(kind*plane+y*w+x);
          const u=a[i]+256*a[i+1], v=a[i+2]+256*a[i+3];
          if(u>=w||v>=h/5||types[v*w+u]!==kind)return false;
          const dist=(cx,cy)=>(40*(cx-x))**2+(10*(cy-y))**2;
          const best=dist(u,v);
          for(let j=0;j<plane;j++){
            if(types[j]===kind&&dist(j%w,Math.floor(j/w))<best)return false;
          }
        }
      }
      return true;
    }""")
    page.keyboard.press("ArrowRight")
    assert js("view.zoom.pan[0]>0 && other.zoom.pan[0]===0")
    page.keyboard.press("End")
    assert js("view.lens.span===.15 && view.zoom.pan[0]===0")
    assert "Basal layer" in js("view.lens.node.innerText")
    page.keyboard.press("Home")
    assert js(
        "view.zoom.level===0 && view.u.stretch.value===3 && !view.lens.mesh.visible"
    )
    page.get_by_role("button", name="Vessel", exact=True).click()
    js("view.show(10.2)")
    assert js("view.lens.node.innerText.includes('Clotting') && view.stateIndex===0")
    assert js("view.lens.flags[5]===32769 && view.lens.node.innerText.includes('2/16')")
    assert js("""() => {
        const a=view.lens.readings;
        return Array.from({length:16},(_,d)=>a[(16*5+d)*4+3])
          .every((b,d)=>b===(d===0||d===15?255:0));
    }""")
    assert js("view.lens.notes.light.label.includes('Vessels 14.0%')")
    # The six destinations are readable without seeing their swatches.
    summary = page.locator("summary").filter(has_text="Energy")
    summary.focus()
    page.keyboard.press("Enter")
    assert js("""() => {
      const {details,items}=view.lens.notes.light;
      return details.open && items.length===6 &&
        items.every(row=>row.number.offsetWidth && row.number.textContent.endsWith("%")) &&
        items.reduce((sum,row)=>sum+parseFloat(row.number.textContent),0)===100;
    }""")
    page.keyboard.press("Escape")
    assert js("!view.lens.notes.light.details.open && view.zoom.level===2")
    assert summary.evaluate("e=>document.activeElement===e")
    js("view.show(11)")
    assert js("view.lens.node.innerText.includes('Clotted') && view.stateIndex===0")
    js("view.show(70.2)")
    assert "Flowing" in js("view.lens.node.innerText")
    js("view.show(10.19999)")
    assert js("view.lens.flags===null && view.stateIndex===0")
    # Compare real GPU pixels. The vessel's left and right edges are just
    # 5 µm from a sample edge in this deliberately coarse x grid.
    js("""() => {
      const gl=view.renderer.getContext(), w=gl.drawingBufferWidth, h=gl.drawingBufferHeight;
      window.probe=(x,z)=>{
        const p=new view.T.Vector3(x,-z,1).project(view.camera);
        const rgb=new Uint8Array(4);
        gl.readPixels(Math.floor(w*(1+p.x)/2),Math.floor(h*(1+p.y)/2),
          1,1,gl.RGBA,gl.UNSIGNED_BYTE,rgb);
        return rgb.slice(0,3).join();
      };
      window.capture=(...points)=>{view.paint();return points.map(([x,z])=>probe(x,z))};
    }""")
    assert js("""() => {
      view.show(10.2);
      const points=Array.from({length:16},(_,i)=>{
        const t=i*Math.PI/8;
        return [1+.13*Math.sin(t),.30-.13*Math.cos(t)];
      });
      const mask=cut.arrays.cooked_walls0;
      const before=capture(...points);
      mask.fill(0);
      const after=capture(...points);
      // Leave only the three deepest directions uninjured. Check the
      // actual wall pixels, including the odd directions between sensors.
      mask.fill(0xfc7f);
      const partial=capture(...points);
      mask.fill(0x8001);
      return points.every((_,i)=>(before[i]!==after[i])===(i===0||i===15)
           && (partial[i]===after[i])===(i>=7&&i<=9));
    }""")
    assert js("""() => {
      view.show(10.1);
      const points=[[.94,.3],[1.06,.3]];
      const lit=capture(...points);
      const raw=view.u.radiance.value, saved=raw.image.data.slice();
      // With identical heat on the two sides, changing just blood's right
      // samples must leave the left visibly unaltered.
      for(let i=0;i<saved.length;i+=4)if(saved[i+2]===3)
        raw.image.data[i]=raw.image.data[i+1]=0;
      raw.needsUpdate=true;
      const shadow=capture(...points);
      raw.image.data.set(saved);raw.needsUpdate=true;
      return lit[0]===shadow[0] && lit[1]!==shadow[1];
    }""")
    toggle = page.get_by_role("checkbox", name="Light during pulse")
    assert toggle.is_checked()
    before = js("capture([1.06,.3])")
    toggle.uncheck()
    assert js("view.u.light.value===1 && view.u.overlay.value===0")
    assert before != js("capture([1.06,.3])")
    toggle.focus()
    page.keyboard.press("Space")
    assert toggle.is_checked()
    assert before == js("capture([1.06,.3])")
    js("view.show(10.2)")
    assert js("!view.u.light.value && !view.u.overlay.value")
    after = js("capture([1.06,.3])")
    toggle.uncheck()
    assert after == js("capture([1.06,.3])")
    toggle.check()
    assert js("view.stateIndex===0 && other.zoom.level===0")
    assert js("""() => {
      view.show(10);
      const s=view.u.slice.value, data=s.image.data, saved=data.slice();
      const points=[[1.114,.30],[1.148,.30]], before=capture(...points);
      for(let i=0;i<data.length;i+=4)if(data[i+2]===1)data[i]=185;
      s.needsUpdate=true;
      const after=capture(...points);
      data.set(saved);
      s.needsUpdate=true;
      return before[0]===after[0] && before[1]!==after[1];
    }""")
    # At 129 µm the nearest bin is labelled dermis, but the point lies
    # inside the curved wall. Its light must come from wall samples only.
    assert js("""() => {
      view.show(10.1);
      const s=view.u.radiance.value, data=s.image.data, saved=data.slice();
      const sample=()=>capture([1.13,.30],[1.145,.30],[1.119,.30]);
      const before=sample();
      for(let i=0;i<data.length;i+=4)if(data[i+2]===4)data[i]=data[i+1]=0;
      s.needsUpdate=true;
      const changed=sample();
      data.set(saved);
      s.needsUpdate=true;
      return before[0]!==changed[0] && before[1]===changed[1] && before[2]===changed[2];
    }""")
    # Compare tissue colour with and without damage at equal temperature.
    # A 1 mm² burn appears only at the later state, and can coexist with
    # frostbite in the same square. Scrubbing backward removes it again.
    assert js("""() => {
      view.zoom.go(3,false);
      view.show(11);
      if(view.lens.node.innerText.includes("Living cells")||!view.lens.notes.rows[3].hidden)return false;
      const points=[[.96,.042],[1.04,.042]];
      const injured=capture(...points);
      const s=view.u.slice.value, a=s.image.data, saved=a.slice();
      for(let k=0;k<a.length;k+=4)if(a[k+2]===0)a[k+1]=0;
      s.needsUpdate=true;
      const healthy=capture(...points);
      a.set(saved);s.needsUpdate=true;
      if(injured[0]!==healthy[0]||injured[1]===healthy[1])return false;
      view.show(20.19);
      const status=()=>view.lens.notes.rows[3].textContent;
      if(status()!=="Frostbite")return false;
      const surface=[[.96,.0004],[1.04,.0004]];
      const earlier=capture(...surface);
      view.show(20.2);
      if(status()!=="Burn · Frostbite")return false;
      const later=capture(...surface);
      view.show(20.19);
      return status()==="Frostbite"&&earlier[0]===later[0]&&earlier[1]!==later[1];
    }""")
    js("view.zoom.go(2,false)")
    # Two real touch points in Blink, on the other independent viewer.
    touch = page.context.new_cdp_session(page)
    box = page.locator("canvas").last.bounding_box()
    for event, dist in [("touchStart", 20), ("touchMove", 95), ("touchEnd", 0)]:
        points = (
            [
                {"x": box["x"] + 180 + side * dist, "y": box["y"] + 220}
                for side in (-1, 1)
            ]
            if dist
            else []
        )
        touch.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": points})
    touch.detach()
    page.wait_for_function("other.zoom.level>=1", timeout=4000)
    assert js("view.zoom.level===2")
    check_zoom_labels(page, axe)
    check_offcentre(page)
    check_zoom_labels(page, None, at=20.2)
    # Early films have neither a light ledger nor a wall mask.
    js("""() => {
      view.load(film);view.show(10.2);view.zoom.go(2,false);
    }""")
    assert js(
        "view.lens.notes.light.root.hidden && !view.lens.flags && !view.u.fluence.value"
    )
    assert "No recorded vessel" in js("view.lens.node.innerText")
    js("view.show(20.2)")
    assert "Burn outside cut" in js("view.lens.node.innerText")
    # This coarser film has no recorded wall cells. The missing layer
    # must remain unmeasured, without spilling another material into it.
    assert js("view.u.nearestSample.value.image.data.slice(-4).every(v=>v===255)")
    js("view.zoom.go(0,false); view.show(120)")


def check_offcentre(page):
    """Keep the chosen line and the incident beam in separate coordinates."""
    js = page.evaluate
    js("""async () => {
      const {read}=await import('/skin.js');
      const hurt=window.hurt=await read('/offcentre');
      const safe=window.safe=structuredClone(hurt);
      safe.head.result.hurt_mm=[];
      safe.head.shots[0].injured_mm=[-.5,1.5,1.5,2.5];
      safe.head.trace.at(-1).at_mm=[.75,-1.5];
      for(const field of ["burnt","frozen","frozen0","cooked0"]) safe.arrays[field].fill(0);
      safe.arrays.heat0.fill(96);
      view.load(hurt);
      view.zoom.go(1,false);
      view.show(10.1);
    }""")
    assert js("view.u.cut.value===1.5 && view.u.spot.value.y===-1.5")
    assert js("Math.abs(view.u.beamHalf.value-Math.sqrt(3.5**2-3**2))<1e-9")
    # Sample both sides of a chord in the air. Scattered light below the
    # surface must still be read from the film, even outside that chord.
    assert js("""() => {
      const points=[[2.60,-.04],[2.94,-.04],[2.94,.04]];
      const toggle=view.lens.notes.light.toggle;
      const on=capture(...points);
      toggle.checked=false;const off=capture(...points);
      toggle.checked=true;
      return on[0]!==off[0] && on[1]===off[1] && on[2]!==off[2];
    }""")
    assert js("""() => {
      const points=[[2.26,.005],[2.72,.005]];
      view.u.wet.value=0;
      const empty=capture(...points);
      view.u.wet.value=2.99;
      const miss=capture(...points);
      view.u.wet.value=3.35;
      const hit=capture(...points);
      return empty.join()===miss.join() && hit[0]!==empty[0] && hit[1]===empty[1];
    }""")
    # Frostbite can lie between two beams. This line misses the direct
    # light entirely, while coolant and measured scattered light reach it.
    assert js("""() => {
      const between=structuredClone(hurt);
      between.head.trace.at(-1).at_mm=[1,-2.25];
      between.arrays.burnt.fill(0);
      view.load(between);
      view.zoom.go(1,false);
      view.show(10);
      if(view.beam.visible || view.u.beamHalf.value!==0 || view.u.wet.value!==4) return false;
      const points=[[1.5,-.04],[1.5,.04],[1.5,.005]];
      const lit=capture(...points);
      view.lens.notes.light.toggle.checked=false;
      const off=capture(...points);
      view.u.wet.value=0;
      const dry=capture(...points);
      view.lens.notes.light.toggle.checked=true;
      view.zoom.go(0,false);
      return view.beam.visible && lit[0]===off[0] && lit[1]!==off[1] && off[2]!==dry[2];
    }""")
    # Check the two ends of the recorded [-3, 5] mm strip. The wider
    # view stays inside the data. The cell view centres on the injury
    # even when that square is outside the beam.
    assert js("""() => {
      for (const x of [-2.5,4.5]) {
        const edge=structuredClone(hurt);
        edge.head.shots[0].injured_mm=[x];
        edge.head.trace.at(-1).at_mm=[1,-3.5];
        view.load(edge);
        view.show(10);
        view.zoom.go(1,false);
        const c=view.camera;
        if(view.beam.visible || c.position.x+c.left < -3 || c.position.x+c.right > 5) return false;
        view.zoom.go(3,false);
        if(view.beam.visible || c.position.x!==x) return false;
      }
      return true;
    }""")
    # Reverse the offset. The full view keeps only y <= cut, so the wet
    # cap vanishes behind the cut when it shrinks below the offset.
    assert js("""() => {
      const reverse=structuredClone(hurt);
      reverse.head.trace.at(-1).at_mm=[1,4.5];
      view.load(reverse);
      view.zoom.go(0,false);
      view.show(10);
      const visible=!view.tags.get("coolant").hidden;
      view.show(10.2);
      const hidden=view.tags.get("coolant").hidden;
      view.load(hurt);
      return visible && hidden;
    }""")
    # Time of the last cold reading, independent of both the instantaneous
    # temperature and the later 1 mm² decision.
    js("view.zoom.go(3,false);view.show(10.19999)")
    assert "Frozen to" not in js("view.lens.node.innerText")
    js("view.show(10.2)")
    assert "Frozen to 20 µm" in js("view.lens.node.innerText")
    js("view.show(11)")
    assert "Below −20" not in js("view.lens.node.innerText")
    assert "Frozen to 20 µm" in js("view.lens.node.innerText")
    assert "Frostbite" not in js("view.lens.node.innerText")
    assert js("""() => {
      const points=[[1.45,.014],[1.54,.014],[1.54,.04]];
      const tex=view.u.slice.value,bytes=tex.image.data, saved=bytes.slice();
      const ice=capture(...points);
      for(let i=3;i<bytes.length;i+=4)bytes[i]=0;
      tex.needsUpdate=true;
      const clear=capture(...points);
      bytes.set(saved);tex.needsUpdate=true;
      return ice[0]===clear[0] && ice[1]!==clear[1] && ice[2]===clear[2];
    }""")
    js("""() => {
      other.load(safe);
      for(const v of [view,other]){v.show(20.2);v.zoom.go(3,false);}
    }""")
    assert js("view.camera.position.x===1.5 && other.camera.position.x===1.5")
    assert js("view.frozen.length===1 && !other.frozen.length && !other.burns.length")
    assert "Burn · Frostbite" in js("view.lens.node.innerText")
    assert "다른 로봇이 화상을 낸 자리" in js("other.lens.node.innerText")
    assert "동상" not in js("other.lens.node.innerText")
    local = js("view.canvas.getAttribute('aria-description')")
    assert "Heat damage in this strip" in local and "Wall injury" not in local
    assert "Frozen to 20 µm" in local and "Burn area 1 mm²" in local
    assert "열 손상이 없습니다" in js("other.canvas.getAttribute('aria-description')")
    js("""() => {
      view.load(null);
      other.load(hurt);
      other.show(20.2);
      other.zoom.go(1,false);
      view.load(safe);
      view.show(20.2);
      view.zoom.go(3,false);
    }""")
    assert "동상" in js("other.lens.node.innerText")
    assert "다른 로봇" not in js("other.lens.node.innerText")
    assert "Site of the other robot" in js("view.lens.node.innerText")
    assert js("view.camera.position.x===1.5")
    # The comparison site belongs to the file, not its neighbour. It
    # must survive a cold load of the safe film on its own.
    js("other.load(null);view.load(safe);view.show(20.2);view.zoom.go(3,false)")
    assert js(
        "view.camera.position.x===1.5 && !view.burns.length && !view.frozen.length"
    )
    local = js("view.canvas.getAttribute('aria-description')")
    assert "Site of the other robot" in local
    assert "No recorded heat damage" in local and "Burn area 0 mm²" in local
    js("""() => {
      const unrelated = structuredClone(hurt);
      unrelated.head.shots[0].injured_mm=[-.5,2.5];
      other.load(unrelated);other.show(20.2);other.zoom.go(3,false);
    }""")
    assert js("other.camera.position.x===2.5 && view.camera.position.x===1.5")
    print("Off-axis beam and coolant, paired section, reheated frozen cells OK")


def check_zoom_labels(page, axe, at=10.2):
    """Exercise both columns with the policy picture in the bottom corner."""
    js = page.evaluate
    if axe:
        page.add_script_tag(content=axe.read_text(encoding="utf-8"))
    for theme in ("light", "dark"):
        js("theme=>document.documentElement.dataset.theme=theme", theme)
        # Also check the expanded light ledger. The leaders and ruler
        # must leave it and the camera inset clear on narrow screens.
        for level, expanded in ((z, e) for z in (1, 2, 3) for e in (False, True)):
            js(
                """([level,expanded,at])=>{
              for(const v of [view,other]){
                v.show(at);
                v.zoom.go(level,false);
                v.lens.notes.light.details.open=expanded;
                v.paint();
                const n=v.lens.notes, panel=v.canvas.getBoundingClientRect();
                if(!v.zoom.buttons[level].matches('[aria-pressed=true]'))
                  throw Error("Zoom button");
                // axe can miss white text on the article's white background
                // when there is a canvas behind the inset.
                const d=n.light.details, style=getComputedStyle(d);
                if(style.backgroundColor!=="rgba(0, 0, 0, 0)" || style.borderWidth!=="0px" ||
                   style.margin!=="0px" || style.padding!=="0px" || style.borderRadius!=="0px")
                  throw Error("Article styling on the energy breakdown");
                const title=document.createRange();
                title.selectNodeContents(d.querySelector("summary").firstChild);
                if(title.getBoundingClientRect().right+4>n.light.box.getBoundingClientRect().left)
                  throw Error("Energy heading overlaps the light switch");
                const marks=n.marks.slice(0,n.shown).map(m=>m.label);
                const shown=Array.from(v.canvas.parentNode.querySelectorAll("img,.mode"));
                const controls=[v.zoom.root, ...n.rows, ...marks, n.legend, n.light.root, ...shown];
                const boxes=[];
                for(const el of controls){
                  if(el.hidden)continue;
                  const r=el.getBoundingClientRect();
                  if(r.left<panel.left||r.top<panel.top||r.right>panel.right||r.bottom>panel.bottom)
                    throw Error("Off canvas: "+el.textContent);
                  for(const [prev,b] of boxes)if(r.left<b.right && r.right>b.left &&
                        r.top<b.bottom && r.bottom>b.top)
                    throw Error(prev+" covers "+el.textContent);
                  boxes.push([el.textContent||"inset",r]);
                }
              }
            }""",
                [level, expanded, at],
            )
            if axe:
                errors = js("""async () => (await axe.run(document, {
                  runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21a","wcag21aa"]},
                })).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])""")
                assert not errors, errors
    print(
        "Zoom controls, true proportions, 16-bit rings, clotting, light and cold depth OK"
    )
    if axe:
        print("axe, both themes OK")


def check_panels(page, axe):
    """Two independent cameras, the labels of the real page and a late injury."""
    js = page.evaluate
    js("""async () => {
      const {open} = await import('/skin.js');
      const parent=view.canvas.parentNode;
      parent.style.cssText="flex:none;width:360px;height:480px";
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
        const img=document.createElement('img');
        img.alt=v.en?"Camera and temperature seen by the policy":"정책이 받은 사진과 온도";
        panel.append(img,mode);
        v.resize(); v.show(10.2);
        if(v.width!==360||v.height!==480)throw Error("Expected a 360 by 480 canvas");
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
    check_zoom(page, axe)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--axe", type=Path, help="Optional local axe.min.js")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
        )
        check(browser.new_page(), args.axe)
        browser.close()
    print(
        "OK cheek film, sprays, drying, burn and frostbite, cut, pulse, refill and reduced motion"
    )
