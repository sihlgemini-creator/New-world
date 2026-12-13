import os

# Read extracted assets
with open(r'e:\FINBRIDGE EXPO\assets_logo.txt', 'r', encoding='utf-8') as f:
    LOGO_B64 = f.read().strip()

with open(r'e:\FINBRIDGE EXPO\assets_bg.txt', 'r', encoding='utf-8') as f:
    BG_B64 = f.read().strip()

html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SIHL | From Strategy to Automated Execution</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:100%;height:100%;overflow:hidden;background:#0a1628;font-family:'Inter',system-ui,-apple-system,sans-serif;color:#fff}
body{user-select:none;-webkit-font-smoothing:antialiased}
.deck{width:100vw;height:100vh;position:relative;overflow:hidden}

/* TOP TICKER */
.ticker{position:absolute;top:0;left:0;right:0;height:34px;z-index:400;background:linear-gradient(90deg,#1a0b4d,#21066e,#0d2452,#1a0b4d);overflow:hidden;display:flex;align-items:center;border-bottom:1px solid rgba(115,182,43,.35)}
.ticker-track{display:flex;white-space:nowrap;animation:tick 28s linear infinite}
@keyframes tick{0%{transform:translateX(0)}100%{transform:translateX(-50%)}}
.tk{display:inline-flex;align-items:center;padding:0 26px;color:rgba(255,255,255,.8);font-size:10px;font-weight:700;letter-spacing:2px;text-transform:uppercase}
.tk::after{content:'';width:4px;height:4px;border-radius:50%;background:#73b62b;margin-left:22px;opacity:.6}

/* PROGRESS BAR */
.pbar{position:absolute;top:0;left:0;height:3px;z-index:500;background:linear-gradient(90deg,#73b62b,#2051a5);transition:width .4s ease}

/* SLIDES COMMON */
.slide{position:absolute;inset:0;opacity:0;visibility:hidden;transform:translateX(50px);transition:opacity .5s ease,transform .6s cubic-bezier(.2,.75,.2,1),visibility .5s;background:linear-gradient(135deg,#0d1f3c 0%,#0a1628 50%,#0f2044 100%);overflow:hidden;display:flex;align-items:center;justify-content:center}
.slide.active{opacity:1;visibility:visible;transform:none;z-index:10}
.slide::before{content:'';position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.02) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.02) 1px,transparent 1px);background-size:60px 60px;pointer-events:none}
.inner{position:relative;z-index:10;width:100%;max-width:1180px;padding:44px 5vw 64px;height:100%;display:flex;flex-direction:column;justify-content:center}

/* TYPOGRAPHY */
.kick{font-size:10.5px;letter-spacing:3.5px;font-weight:800;color:#73b62b;text-transform:uppercase;margin-bottom:8px;display:flex;align-items:center;gap:10px;opacity:0;transform:translateY(12px);transition:all .45s ease .1s}
.kick::before{content:'';width:22px;height:2px;background:linear-gradient(90deg,#73b62b,#2051a5)}
.slide.active .kick{opacity:1;transform:none}

.h1{font-size:clamp(28px,3.5vw,52px);font-weight:900;line-height:1.06;letter-spacing:-1.8px;opacity:0;transform:translateY(16px);transition:all .5s ease .18s}
.h1 .grn{color:#73b62b}.h1 .blu{color:#4a9eff}.h1 .wht{color:#fff}
.slide.active .h1{opacity:1;transform:none}

.h2{font-size:clamp(19px,2.1vw,30px);font-weight:800;line-height:1.15;letter-spacing:-1px;opacity:0;transform:translateY(14px);transition:all .45s ease .18s}
.h2 .grn{color:#73b62b}.h2 .blu{color:#4a9eff}.h2 .red{color:#ef4444}
.slide.active .h2{opacity:1;transform:none}

.sline{color:rgba(255,255,255,.65);font-size:clamp(11.5px,0.95vw,14px);line-height:1.45;max-width:760px;margin-top:5px;margin-bottom:10px;opacity:0;transform:translateY(10px);transition:all .45s ease .25s}
.slide.active .sline{opacity:1;transform:none}

/* ON-SCREEN NAV CONTROLS */
.nav-arrow{position:absolute;top:50%;transform:translateY(-50%);z-index:300;width:40px;height:40px;border-radius:50%;background:rgba(10,22,40,.7);border:1px solid rgba(255,255,255,.18);color:#fff;display:flex;align-items:center;justify-content:center;cursor:pointer;transition:all .25s ease;backdrop-filter:blur(8px)}
.nav-arrow:hover{background:#73b62b;border-color:#73b62b;color:#0a1628;transform:translateY(-50%) scale(1.1);box-shadow:0 0 16px rgba(115,182,43,.4)}
.nav-arrow.prev{left:1.2vw}
.nav-arrow.next{right:3.2vw}
.nav-arrow svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:2.5}

/* FOOTER */
.footer{position:absolute;bottom:0;left:0;right:0;height:52px;z-index:50;background:linear-gradient(90deg,#1a0b4d,#21066e,#0d2452);display:flex;align-items:center;justify-content:space-between;padding:0 4vw}
.footer::before{content:'';position:absolute;right:0;top:0;width:32%;height:100%;background:linear-gradient(135deg,transparent 25%,rgba(115,182,43,.18) 65%,rgba(115,182,43,.3));clip-path:polygon(28% 0,100% 0,100% 100%,0% 100%)}
.f-brand{display:flex;align-items:center;gap:10px;position:relative;z-index:2}
.f-brand img{height:25px}
.f-brand span{color:#8bc34a;font-size:11px;font-weight:700;font-style:italic}
.f-mid{color:#fff;font-size:10px;font-weight:700;letter-spacing:1.8px;text-transform:uppercase;position:relative;z-index:2}
.f-right{color:rgba(255,255,255,.55);font-size:9.5px;font-weight:600;position:relative;z-index:2}
.f-right span{margin:0 3px}
.f-right span:not(:last-child)::after{content:'|';margin-left:8px;color:rgba(255,255,255,.25)}

/* NAVIGATION DOTS & COUNTERS */
.ndots{position:absolute;right:1.1vw;top:50%;transform:translateY(-50%);z-index:200;display:flex;flex-direction:column;gap:5px}
.ndot{width:6.5px;height:6.5px;border-radius:50%;background:rgba(255,255,255,.18);cursor:pointer;border:none;padding:0;transition:all .25s}
.ndot:hover{background:rgba(255,255,255,.45)}
.ndot.on{background:#73b62b;transform:scale(1.35);box-shadow:0 0 0 3px rgba(115,182,43,.25)}
.scounter{position:absolute;bottom:60px;left:4vw;z-index:200;font-size:11px;font-weight:700;color:rgba(255,255,255,.4);display:flex;align-items:center;gap:5px}
.scounter .cur{color:#fff;font-size:14px;font-weight:800}
.scounter .sep{width:12px;height:1px;background:rgba(255,255,255,.3)}
.shint{position:absolute;bottom:60px;right:4vw;z-index:200;color:rgba(255,255,255,.35);font-size:9px;font-weight:600;letter-spacing:.5px}

/* EXPANDABLE INTERACTION ENGINE */
.exp-btn{display:inline-flex;align-items:center;gap:4px;font-size:9.5px;font-weight:800;letter-spacing:.8px;text-transform:uppercase;color:#73b62b;background:rgba(115,182,43,.1);border:1px solid rgba(115,182,43,.25);padding:2px 8px;border-radius:4px;margin-top:6px;cursor:pointer;transition:all .2s ease;width:fit-content}
.exp-btn:hover{background:rgba(115,182,43,.25);border-color:#73b62b;color:#fff}
.exp-detail{max-height:0;overflow:hidden;opacity:0;transition:max-height .35s cubic-bezier(0,1,0,1),opacity .3s ease;font-size:10.5px;color:rgba(255,255,255,.8);line-height:1.45;margin-top:0}
.expanded .exp-detail{max-height:160px;opacity:1;margin-top:6px;transition:max-height .4s ease-in-out,opacity .3s ease .1s}
.expanded .exp-btn{background:rgba(115,182,43,.3);border-color:#73b62b;color:#fff}

/* S1 CINEMATIC */
.s1 .bgimg{position:absolute;inset:0;background:linear-gradient(90deg,rgba(8,18,38,.98) 0%,rgba(8,18,38,.88) 45%,rgba(8,18,38,.55) 100%),url("data:image/jpeg;base64,__BG_B64__");background-size:cover;background-position:center;animation:kenburns 22s ease-in-out infinite alternate}
@keyframes kenburns{0%{transform:scale(1)}100%{transform:scale(1.08)}}
.s1 .cine-logo{height:46px;margin-bottom:18px;opacity:0;transform:translateY(16px);transition:all .5s ease .1s}
.s1 .cine-kicker{font-size:11px;letter-spacing:3.5px;font-weight:800;color:#73b62b;text-transform:uppercase;margin-bottom:12px;display:flex;align-items:center;gap:12px;opacity:0;transform:translateY(16px);transition:all .5s ease .2s}
.s1 .cine-kicker::before{content:'';width:28px;height:2px;background:linear-gradient(90deg,#73b62b,#2051a5)}
.s1 .cine-line1{font-size:clamp(34px,4.5vw,66px);font-weight:900;line-height:1.02;letter-spacing:-2px;color:#fff;opacity:0;transform:translateY(24px);transition:all .55s ease .3s}
.s1 .cine-line2{font-size:clamp(34px,4.5vw,66px);font-weight:900;line-height:1.02;letter-spacing:-2px;color:#73b62b;opacity:0;transform:translateY(24px);transition:all .55s ease .42s}
.s1 .cine-line3{font-size:clamp(34px,4.5vw,66px);font-weight:900;line-height:1.02;letter-spacing:-2px;color:#fff;opacity:0;transform:translateY(24px);transition:all .55s ease .54s}
.s1 .cine-rule{width:0;height:3px;background:linear-gradient(90deg,#73b62b,#2051a5,transparent);margin:18px 0;transition:width .7s ease .65s}
.s1 .cine-sub{font-size:clamp(12.5px,1.15vw,16px);font-weight:400;color:rgba(255,255,255,.7);line-height:1.45;max-width:620px;opacity:0;transform:translateY(16px);transition:all .5s ease .75s}
.s1 .cine-badges{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px;opacity:0;transform:translateY(14px);transition:all .5s ease .85s}
.s1 .c-badge{padding:5px 12px;border-radius:4px;font-size:9.5px;font-weight:800;letter-spacing:1.5px;text-transform:uppercase;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.12);color:rgba(255,255,255,.8)}
.slide.active .s1 .cine-logo,.slide.active .s1 .cine-kicker,.slide.active .s1 .cine-line1,.slide.active .s1 .cine-line2,.slide.active .s1 .cine-line3,.slide.active .s1 .cine-sub,.slide.active .s1 .cine-badges{opacity:1;transform:none}
.slide.active .s1 .cine-rule{width:280px}
.s1 .candles{position:absolute;right:8vw;top:50%;transform:translateY(-50%);display:flex;gap:12px;align-items:center;opacity:.28;pointer-events:none}
.s1 .cnd{width:16px;border-radius:2px;position:relative}
.s1 .cnd.up{background:#73b62b}.s1 .cnd.dn{background:#ef4444}
.s1 .cnd::before{content:'';position:absolute;left:50%;transform:translateX(-50%);width:2px}
.s1 .cnd.up::before{background:#73b62b}
.s1 .cnd.dn::before{background:#ef4444}
.s1 .cnd.u1{height:80px}.s1 .cnd.u1::before{top:-12px;height:12px}
.s1 .cnd.u2{height:110px}.s1 .cnd.u2::before{bottom:-15px;height:15px}
.s1 .cnd.d1{height:65px}.s1 .cnd.d1::before{top:-10px;height:10px}
.s1 .cnd.u3{height:125px}.s1 .cnd.u3::before{top:-14px;height:14px}
.s1 .cnd.u4{height:90px}.s1 .cnd.u4::before{bottom:-10px;height:10px}
.s1 .cnd.d2{height:55px}.s1 .cnd.d2::before{bottom:-12px;height:12px}
.s1 .cnd.u5{height:130px}.s1 .cnd.u5::before{top:-10px;height:10px}
.s1 .cnd.u6{height:95px}.s1 .cnd.u6::before{top:-8px;height:8px}

/* S2 PROBLEM */
.s2 .bigq{font-size:clamp(26px,3.2vw,48px);font-weight:900;letter-spacing:-1.8px;line-height:1.05;margin-bottom:1.2vh}
.s2 .bigq .grn{color:#73b62b}
.s2 .narrative-box{background:rgba(32,81,165,.1);border-left:3px solid #4a9eff;padding:10px 16px;border-radius:0 8px 8px 0;margin-bottom:2vh;font-size:clamp(11.5px,0.95vw,13px);color:rgba(255,255,255,.8);line-height:1.45;max-width:920px;opacity:0;transform:translateY(14px);transition:all .5s ease .25s}
.slide.active .s2 .narrative-box{opacity:1;transform:none}
.s2 .tri{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:2vh}
.s2 .tri-item{text-align:left;padding:16px 16px;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:10px;opacity:0;transform:translateY(16px);transition:all .45s ease;cursor:pointer}
.s2 .tri-item:nth-child(1){transition-delay:.35s}.s2 .tri-item:nth-child(2){transition-delay:.5s}.s2 .tri-item:nth-child(3){transition-delay:.65s}
.slide.active .s2 .tri-item{opacity:1;transform:none}
.s2 .tri-item:hover,.s2 .tri-item.expanded{border-color:rgba(115,182,43,.4);background:rgba(115,182,43,.04)}
.s2 .tri-word{font-size:clamp(14px,1.3vw,19px);font-weight:900;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:4px}
.s2 .tri-word.d{color:#4a9eff}.s2 .tri-word.s{color:#73b62b}.s2 .tri-word.c{color:#a78bfa}
.s2 .tri-desc{font-size:11px;color:rgba(255,255,255,.65);line-height:1.4}
.s2 .closing{font-size:clamp(14px,1.4vw,20px);font-weight:800;letter-spacing:-.5px;color:rgba(255,255,255,.9);opacity:0;transition:all .5s ease .85s}
.s2 .closing em{color:#73b62b;font-style:normal}
.slide.active .s2 .closing{opacity:1}

/* S3 HUMAN LAYER */
.s3 .arch{font-size:clamp(22px,2.4vw,36px);font-weight:900;letter-spacing:-1px;margin-bottom:.8vh}
.s3 .arch .grn{color:#73b62b}
.s3 .core-banner{background:rgba(115,182,43,.08);border:1px solid rgba(115,182,43,.25);border-radius:8px;padding:9px 16px;margin-bottom:1.6vh;font-size:clamp(11.5px,1vw,13.5px);font-weight:700;color:#73b62b;opacity:0;transform:translateY(12px);transition:all .5s ease .25s}
.slide.active .s3 .core-banner{opacity:1;transform:none}
.s3 .stages3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:1.6vh}
.s3 .stage-card{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:10px;padding:14px;opacity:0;transform:translateY(14px);transition:all .45s ease;cursor:pointer}
.s3 .stage-card:nth-child(1){transition-delay:.35s;border-top:3px solid #4a9eff}
.s3 .stage-card:nth-child(2){transition-delay:.5s;border-top:3px solid #a78bfa}
.s3 .stage-card:nth-child(3){transition-delay:.65s;border-top:3px solid #73b62b}
.slide.active .s3 .stage-card{opacity:1;transform:none}
.s3 .stage-card:hover,.s3 .stage-card.expanded{background:rgba(255,255,255,.05);border-color:rgba(115,182,43,.4)}
.s3 .stage-num{font-size:9px;font-weight:800;letter-spacing:1.5px;color:rgba(255,255,255,.4);text-transform:uppercase;margin-bottom:3px}
.s3 .stage-title{font-size:12.5px;font-weight:800;letter-spacing:.5px;text-transform:uppercase;margin-bottom:3px}
.s3 .stage-desc{font-size:10.5px;color:rgba(255,255,255,.65);line-height:1.4}
.s3 .prog-chain{display:flex;align-items:center;justify-content:center;gap:10px;background:rgba(0,0,0,.25);padding:6px 16px;border-radius:30px;width:fit-content;margin:0 auto 1.4vh;opacity:0;transition:all .5s ease .85s}
.s3 .prog-step{font-size:10.5px;font-weight:800;letter-spacing:1.5px;text-transform:uppercase;color:#fff}
.s3 .prog-arr{color:#73b62b;font-weight:900}
.slide.active .s3 .prog-chain{opacity:1}
.s3 .distinction{display:flex;align-items:center;justify-content:space-between;background:rgba(32,81,165,.12);border:1px solid rgba(74,158,255,.2);border-radius:8px;padding:10px 16px;opacity:0;transition:all .5s ease 1s}
.slide.active .s3 .distinction{opacity:1}
.s3 .dist-main{font-size:clamp(12px,1.05vw,14px);font-weight:800;color:#fff}
.s3 .dist-sub{font-size:10.5px;color:rgba(255,255,255,.6);max-width:540px;text-align:right}

/* S4 WHY NOW */
.s4 .forces{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:1.6vh 0}
.s4 .force{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:10px;padding:16px 14px;text-align:left;opacity:0;transform:translateY(16px);transition:all .45s ease;cursor:pointer}
.s4 .force:nth-child(1){transition-delay:.25s}.s4 .force:nth-child(2){transition-delay:.4s}.s4 .force:nth-child(3){transition-delay:.55s}.s4 .force:nth-child(4){transition-delay:.7s}
.slide.active .s4 .force{opacity:1;transform:none}
.s4 .force:hover,.s4 .force.expanded{border-color:rgba(115,182,43,.4);background:rgba(115,182,43,.04)}
.s4 .f-icon{width:32px;height:32px;margin-bottom:8px;border-radius:8px;display:flex;align-items:center;justify-content:center;background:rgba(115,182,43,.1)}
.s4 .f-icon svg{width:16px;height:16px;stroke:#73b62b;fill:none;stroke-width:2}
.s4 .f-word{font-size:clamp(11.5px,1.05vw,14px);font-weight:900;letter-spacing:1.2px;text-transform:uppercase;margin-bottom:4px;color:#fff}
.s4 .f-line{font-size:10.5px;color:rgba(255,255,255,.65);line-height:1.4}
.s4 .conclusion{text-align:center;font-size:clamp(16px,1.6vw,25px);font-weight:900;letter-spacing:-.5px;opacity:0;transition:all .5s ease .9s}
.s4 .conclusion .grn{color:#73b62b}
.slide.active .s4 .conclusion{opacity:1}
.s4 .srcnote{text-align:center;font-size:9.5px;color:rgba(255,255,255,.4);margin-top:4px;opacity:0;transition:all .4s ease 1.1s}
.slide.active .s4 .srcnote{opacity:1}

/* S5 ALGO PIPELINE */
.s5 .def-card{background:rgba(74,158,255,.08);border:1px solid rgba(74,158,255,.2);border-radius:8px;padding:9px 16px;margin-bottom:1.5vh;font-size:clamp(11px,0.95vw,13px);color:rgba(255,255,255,.85);line-height:1.45;opacity:0;transform:translateY(12px);transition:all .45s ease .25s}
.slide.active .s5 .def-card{opacity:1;transform:none}
.s5 .neq{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin-bottom:1.6vh}
.s5 .neq-item{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:9px;padding:12px;opacity:0;transform:translateY(14px);transition:all .45s ease;cursor:pointer}
.s5 .neq-item:nth-child(1){transition-delay:.35s;border-left:3px solid #ef4444}
.s5 .neq-item:nth-child(2){transition-delay:.5s;border-left:3px solid #f59e0b}
.s5 .neq-item:nth-child(3){transition-delay:.65s;border-left:3px solid #73b62b}
.slide.active .s5 .neq-item{opacity:1;transform:none}
.s5 .neq-item:hover,.s5 .neq-item.expanded{background:rgba(255,255,255,.05);border-color:rgba(115,182,43,.4)}
.s5 .neq-head{font-size:10.5px;font-weight:900;letter-spacing:1px;text-transform:uppercase;margin-bottom:3px}
.s5 .neq-head.red{color:#ef4444}.s5 .neq-head.amb{color:#f59e0b}.s5 .neq-head.grn{color:#73b62b}
.s5 .neq-body{font-size:10px;color:rgba(255,255,255,.65);line-height:1.35}
.s5 .pipe{display:flex;align-items:center;gap:0;margin-top:1.2vh;opacity:0;transition:all .55s ease .85s}
.slide.active .s5 .pipe{opacity:1}
.s5 .pnode{flex:1;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:9px;padding:10px 6px;text-align:center;position:relative;transition:all .3s}
.s5 .pnode.lit{border-color:#73b62b;background:rgba(115,182,43,.09);box-shadow:0 0 16px rgba(115,182,43,.18);transform:translateY(-2px)}
.s5 .pnode h5{font-size:10px;font-weight:800;letter-spacing:1px;text-transform:uppercase;margin-bottom:2px}
.s5 .pnode p{font-size:8.5px;color:rgba(255,255,255,.5);line-height:1.25}
.s5 .parrow{width:20px;display:flex;align-items:center;justify-content:center;color:rgba(115,182,43,.6);flex-shrink:0}
.s5 .parrow svg{width:12px;height:12px}
.s5 .pipe-note{text-align:center;font-size:9.5px;color:rgba(255,255,255,.45);margin-top:8px;opacity:0;transition:all .4s ease 1.1s}
.slide.active .s5 .pipe-note{opacity:1}

/* S6 MYTH MACHINE */
.s6 .myth-stage{position:relative;min-height:240px;display:flex;align-items:center;justify-content:center;margin:1.4vh 0}
.s6 .myth-card-x{position:absolute;width:100%;max-width:680px;opacity:0;pointer-events:none;transition:all .5s cubic-bezier(.2,.8,.2,1);transform:translateY(18px) scale(.97);background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:22px 26px}
.s6 .myth-card-x.show{opacity:1;pointer-events:auto;transform:none}
.s6 .myth-head{text-align:center}
.s6 .myth-num{font-size:10px;letter-spacing:2.5px;font-weight:800;color:rgba(255,255,255,.45);text-transform:uppercase;margin-bottom:4px}
.s6 .myth-claim{font-size:clamp(17px,1.8vw,26px);font-weight:900;letter-spacing:-.8px;line-height:1.2}
.s6 .stamp{display:inline-block;padding:4px 14px;border-radius:5px;font-size:10px;font-weight:900;letter-spacing:2.5px;text-transform:uppercase;margin:8px 0}
.s6 .stamp.myth{background:rgba(239,68,68,.15);border:1.5px solid #ef4444;color:#ef4444;transform:rotate(-2deg)}
.s6 .stamp.real{background:rgba(115,182,43,.15);border:1.5px solid #73b62b;color:#73b62b;transform:rotate(1deg)}
.s6 .myth-sub{font-size:12.5px;color:rgba(255,255,255,.75);line-height:1.5;max-width:580px;margin:0 auto}
.s6 .myth-ctrl{display:flex;align-items:center;justify-content:center;gap:14px;margin-top:1.2vh}
.s6 .m-btn{padding:6px 16px;border-radius:6px;border:1px solid rgba(255,255,255,.15);background:rgba(255,255,255,.05);color:#fff;font-size:10px;font-weight:700;cursor:pointer;transition:all .25s;letter-spacing:1px;text-transform:uppercase}
.s6 .m-btn:hover{background:rgba(115,182,43,.15);border-color:#73b62b}
.s6 .m-dots{display:flex;gap:6px}
.s6 .m-dot{width:7px;height:7px;border-radius:50%;background:rgba(255,255,255,.15);cursor:pointer;transition:all .25s}
.s6 .m-dot.on{background:#73b62b;transform:scale(1.3)}
.s6 .final-punch{text-align:center;margin-top:1.2vh;opacity:0;transition:all .5s ease}
.s6 .final-punch.show{opacity:1}
.s6 .backtest-quote{font-size:clamp(12.5px,1.15vw,16px);font-weight:700;color:#4a9eff;font-style:italic;margin-bottom:4px}
.s6 .auto-not-magic{font-size:clamp(16px,1.6vw,24px);font-weight:900;letter-spacing:-.5px}
.s6 .auto-not-magic .red{color:#ef4444}

/* S7 IDEA TO STRATEGY */
.s7 .quote-wrap{background:rgba(32,81,165,.1);border-left:4px solid #2051a5;padding:10px 18px;border-radius:0 8px 8px 0;margin-bottom:1.5vh;opacity:0;transform:translateX(-16px);transition:all .45s ease .25s}
.slide.active .s7 .quote-wrap{opacity:1;transform:none}
.s7 .quote{font-size:clamp(14px,1.4vw,20px);font-weight:800;font-style:italic;color:#4a9eff;margin-bottom:2px}
.s7 .quote-sub{font-size:10.5px;color:rgba(255,255,255,.65)}
.s7 .qgrid6{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:1.5vh}
.s7 .qcard{background:rgba(255,255,255,.03);border:1px solid rgba(74,158,255,.2);border-radius:9px;padding:11px;opacity:0;transform:translateY(12px);transition:all .4s ease;cursor:pointer}
.s7 .qcard:nth-child(1){transition-delay:.35s}.s7 .qcard:nth-child(2){transition-delay:.45s}.s7 .qcard:nth-child(3){transition-delay:.55s}
.s7 .qcard:nth-child(4){transition-delay:.65s}.s7 .qcard:nth-child(5){transition-delay:.75s}.s7 .qcard:nth-child(6){transition-delay:.85s}
.slide.active .s7 .qcard{opacity:1;transform:none}
.s7 .qcard:hover,.s7 .qcard.expanded{border-color:#73b62b;background:rgba(115,182,43,.04)}
.s7 .qnum{font-size:8.5px;font-weight:900;letter-spacing:1.5px;color:#73b62b;text-transform:uppercase;margin-bottom:2px}
.s7 .qtitle{font-size:11px;font-weight:800;letter-spacing:.5px;text-transform:uppercase;color:#fff;margin-bottom:2px}
.s7 .qdesc{font-size:10px;color:rgba(255,255,255,.65);line-height:1.35}
.s7 .amb{text-align:center;font-size:clamp(13px,1.25vw,18px);font-weight:800;color:rgba(255,255,255,.85);opacity:0;transition:all .5s ease 1s}
.s7 .amb .grn{color:#73b62b}
.slide.active .s7 .amb{opacity:1}

/* S8 ARCHITECTURE */
.s8 .arch-flow{display:flex;flex-direction:column;align-items:center;gap:0;margin:1vh 0}
.s8 .arch-row{display:flex;align-items:center;gap:0;width:100%;max-width:920px}
.s8 .anode{flex:1;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:9px;padding:9px 7px;text-align:center;position:relative;transition:all .35s;cursor:pointer}
.s8 .anode.lit,.s8 .anode.expanded{border-color:#73b62b;background:rgba(115,182,43,.09);box-shadow:0 0 16px rgba(115,182,43,.15);transform:scale(1.02)}
.s8 .anode h5{font-size:10px;font-weight:900;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:2px}
.s8 .anode p{font-size:8.5px;color:rgba(255,255,255,.55);line-height:1.25}
.s8 .aarrow{width:22px;display:flex;align-items:center;justify-content:center;color:rgba(115,182,43,.5);flex-shrink:0}
.s8 .aarrow svg{width:12px;height:12px}
.s8 .aarrow.rot{transform:rotate(90deg)}
.s8 .loop-note{text-align:center;margin-top:1vh;font-size:11.5px;font-weight:700;color:rgba(255,255,255,.65);letter-spacing:1px;opacity:0;transition:all .5s ease 1s}
.s8 .loop-note .grn{color:#73b62b}
.slide.active .s8 .loop-note{opacity:1}

/* S9 HARD PART */
.s9 .insight-banner{background:rgba(239,68,68,.08);border-left:3px solid #ef4444;padding:8px 14px;border-radius:0 8px 8px 0;margin-bottom:1.5vh;font-size:clamp(11px,0.95vw,13px);color:rgba(255,255,255,.8);line-height:1.4;opacity:0;transform:translateY(12px);transition:all .45s ease .25s}
.slide.active .s9 .insight-banner{opacity:1;transform:none}
.s9 .split{display:grid;grid-template-columns:1fr auto 1fr;gap:14px;align-items:center;margin-bottom:1.5vh}
.s9 .half{text-align:left;padding:14px 16px;border-radius:9px;opacity:0;transform:translateY(14px);transition:all .45s ease}
.s9 .half.code{background:rgba(239,68,68,.06);border:1px solid rgba(239,68,68,.2);transition-delay:.35s}
.s9 .half.proc{background:rgba(115,182,43,.07);border:1px solid rgba(115,182,43,.25);transition-delay:.5s}
.slide.active .s9 .half{opacity:1;transform:none}
.s9 .half h4{font-size:clamp(14px,1.3vw,18px);font-weight:900;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:3px}
.s9 .half.code h4{color:#ef4444}.s9 .half.proc h4{color:#73b62b}
.s9 .half p{font-size:10.5px;color:rgba(255,255,255,.65);line-height:1.4}
.s9 .vs-mid{font-size:15px;font-weight:900;color:rgba(255,255,255,.3)}
.s9 .chips6{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:1.5vh}
.s9 .chip{padding:8px 11px;border-radius:8px;font-size:10px;font-weight:700;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.09);color:rgba(255,255,255,.75);opacity:0;transform:translateY(10px);transition:all .35s ease;cursor:pointer}
.s9 .chip:nth-child(1){transition-delay:.6s}.s9 .chip:nth-child(2){transition-delay:.7s}.s9 .chip:nth-child(3){transition-delay:.8s}
.s9 .chip:nth-child(4){transition-delay:.9s}.s9 .chip:nth-child(5){transition-delay:1s}.s9 .chip:nth-child(6){transition-delay:1.1s}
.slide.active .s9 .chip{opacity:1;transform:none}
.s9 .chip:hover,.s9 .chip.expanded{border-color:#73b62b;background:rgba(115,182,43,.05)}
.s9 .chip strong{color:#fff;display:block;margin-bottom:2px}
.s9 .hard-punch{text-align:center;font-size:clamp(14px,1.4vw,20px);font-weight:900;letter-spacing:-.5px;opacity:0;transition:all .5s ease 1.25s}
.s9 .hard-punch .grn{color:#73b62b}
.slide.active .s9 .hard-punch{opacity:1}

/* S10 HUMAN+MACHINE */
.s10 .hm-wrap{display:grid;grid-template-columns:1fr auto 1fr;gap:14px;align-items:stretch;margin:1.5vh 0}
.s10 .hm-col{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:10px;padding:16px 16px;opacity:0;transform:translateY(16px);transition:all .45s ease}
.s10 .hm-col.h{transition-delay:.25s;border-color:rgba(74,158,255,.25)}
.s10 .hm-col.m{transition-delay:.45s;border-color:rgba(115,182,43,.25)}
.slide.active .s10 .hm-col{opacity:1;transform:none}
.s10 .hm-col h3{font-size:clamp(14px,1.3vw,18px);font-weight:900;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px}
.s10 .hm-col.h h3{color:#4a9eff}.s10 .hm-col.m h3{color:#73b62b}
.s10 .hm-col ul{list-style:none}
.s10 .hm-col li{padding:6px 0;font-size:11px;color:rgba(255,255,255,.7);border-bottom:1px solid rgba(255,255,255,.05);display:flex;flex-direction:column;gap:1px;cursor:pointer;transition:background .2s}
.s10 .hm-col li:hover,.s10 .hm-col li.expanded{background:rgba(255,255,255,.02)}
.s10 .hm-col li:last-child{border-bottom:none}
.s10 .hm-col li strong{color:#fff;font-size:11.5px}
.s10 .hm-mid{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px}
.s10 .hm-link{width:2px;height:40px;background:linear-gradient(180deg,#4a9eff,#73b62b);opacity:0;transition:all .5s ease .7s}
.s10 .hm-word{font-size:9.5px;font-weight:900;letter-spacing:2px;color:#fff;text-transform:uppercase;opacity:0;transition:all .4s ease .85s}
.slide.active .s10 .hm-link{opacity:1}
.slide.active .s10 .hm-word{opacity:1}
.s10 .hm-lines{text-align:center;margin-top:1vh}
.s10 .hm-line{font-size:clamp(12px,1.15vw,16px);font-weight:800;margin:2px 0;opacity:0;transform:translateY(8px);transition:all .45s ease}
.s10 .hm-line:nth-child(1){transition-delay:1s}.s10 .hm-line:nth-child(2){transition-delay:1.2s}
.s10 .hm-line .blu{color:#4a9eff}.s10 .hm-line .grn{color:#73b62b}
.slide.active .s10 .hm-line{opacity:1;transform:none}

/* S11 CLIENT VALUE */
.s11 .val-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:1.5vh 0}
.s11 .val{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:9px;padding:12px 11px;text-align:left;opacity:0;transform:translateY(14px);transition:all .4s ease;cursor:pointer}
.s11 .val:nth-child(1){transition-delay:.25s}.s11 .val:nth-child(2){transition-delay:.35s}.s11 .val:nth-child(3){transition-delay:.45s}
.s11 .val:nth-child(4){transition-delay:.55s}.s11 .val:nth-child(5){transition-delay:.65s}.s11 .val:nth-child(6){transition-delay:.75s}
.slide.active .s11 .val{opacity:1;transform:none}
.s11 .val:hover,.s11 .val.expanded{border-color:rgba(115,182,43,.4);background:rgba(115,182,43,.04)}
.s11 .val-word{font-size:12px;font-weight:900;letter-spacing:1px;text-transform:uppercase;margin-bottom:2px;color:#73b62b}
.s11 .val-sub{font-size:10px;color:rgba(255,255,255,.65);line-height:1.35}
.s11 .val-final{text-align:center;font-size:clamp(15px,1.5vw,24px);font-weight:900;letter-spacing:-.5px;opacity:0;transition:all .5s ease .9s}
.s11 .val-final .grn{color:#73b62b}
.slide.active .s11 .val-final{opacity:1}
.s11 .val-note{text-align:center;font-size:9.5px;color:rgba(255,255,255,.45);margin-top:4px;opacity:0;transition:all .4s ease 1.1s}
.slide.active .s11 .val-note{opacity:1}

/* S12 CLIENT QUESTIONS */
.s12 .q-list{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin:1.5vh 0;max-width:980px}
.s12 .q-item{display:flex;gap:11px;align-items:flex-start;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:9px;padding:12px 14px;opacity:0;transform:translateX(-14px);transition:all .45s ease;cursor:pointer}
.s12 .q-item:nth-child(1){transition-delay:.25s}.s12 .q-item:nth-child(2){transition-delay:.4s}.s12 .q-item:nth-child(3){transition-delay:.55s}.s12 .q-item:nth-child(4){transition-delay:.7s}
.slide.active .s12 .q-item{opacity:1;transform:none}
.s12 .q-item:hover,.s12 .q-item.expanded{border-color:rgba(115,182,43,.4);background:rgba(115,182,43,.04)}
.s12 .q-num{width:26px;height:26px;border-radius:50%;flex-shrink:0;background:linear-gradient(135deg,#2051a5,#1e40af);display:flex;align-items:center;justify-content:center;font-weight:900;font-size:10.5px;color:#fff}
.s12 .q-content{display:flex;flex-direction:column;gap:2px;flex:1}
.s12 .q-text{font-size:12px;font-weight:800;letter-spacing:.5px;color:#fff}
.s12 .q-subtext{font-size:10px;color:rgba(255,255,255,.6);line-height:1.35}
.s12 .q-final{text-align:center;font-size:clamp(15px,1.5vw,24px);font-weight:900;letter-spacing:-.5px;opacity:0;transition:all .5s ease .9s}
.s12 .q-final .grn{color:#73b62b}
.slide.active .s12 .q-final{opacity:1}

/* S13 TAKEAWAY */
.s13{background:linear-gradient(135deg,#080f1e 0%,#0a1628 50%,#0d1f3c 100%)}
.s13 .inner{align-items:center;text-align:center}
.s13 .tk-line1{font-size:clamp(20px,2.8vw,42px);font-weight:900;letter-spacing:-1.2px;color:rgba(255,255,255,.5);opacity:0;transform:translateY(18px);transition:all .55s ease .3s}
.s13 .tk-line2{font-size:clamp(26px,3.6vw,56px);font-weight:900;letter-spacing:-2.2px;color:#73b62b;margin-top:6px;opacity:0;transform:translateY(22px);transition:all .65s cubic-bezier(.2,.8,.2,1) .65s}
.s13 .tk-rule{width:0;height:2px;background:linear-gradient(90deg,transparent,#73b62b,transparent);margin:2.2vh 0;transition:width .75s ease 1.1s}
.s13 .tk-chain{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;align-items:center}
.s13 .tk-step{padding:6px 14px;border-radius:20px;font-size:10.5px;font-weight:800;letter-spacing:1px;text-transform:uppercase;background:rgba(115,182,43,.08);border:1px solid rgba(115,182,43,.2);color:#73b62b;opacity:0;transform:scale(.8);transition:all .4s ease}
.s13 .tk-arr{color:rgba(255,255,255,.25);font-size:12px;opacity:0;transition:all .3s ease}
.s13 .tk-logo{height:36px;margin-top:3vh;opacity:0;transition:all .55s ease 2s}
.s13 .tk-brand{font-size:9.5px;letter-spacing:3px;color:rgba(255,255,255,.4);text-transform:uppercase;margin-top:7px;opacity:0;transition:all .5s ease 2.2s}
.slide.active .s13 .tk-line1{opacity:1;transform:none}
.slide.active .s13 .tk-line2{opacity:1;transform:none}
.slide.active .s13 .tk-rule{width:200px}
.slide.active .s13 .tk-logo{opacity:1}
.slide.active .s13 .tk-brand{opacity:1}

/* RESPONSIVE */
@media(max-width:1024px){
  .s4 .forces{grid-template-columns:repeat(2,1fr)}
  .s7 .qgrid6{grid-template-columns:repeat(2,1fr)}
  .s9 .chips6{grid-template-columns:repeat(2,1fr)}
  .s11 .val-grid{grid-template-columns:repeat(2,1fr)}
  .s12 .q-list{grid-template-columns:1fr}
  .s10 .hm-wrap{grid-template-columns:1fr}
  .s10 .hm-mid{flex-direction:row;padding:8px 0}
  .s10 .hm-link{width:40px;height:2px}
  .s9 .split{grid-template-columns:1fr}
  .s9 .vs-mid{text-align:center;padding:4px 0}
  .s2 .tri{grid-template-columns:1fr}
  .s3 .stages3{grid-template-columns:1fr}
  .footer{padding:0 3vw}
  .f-mid{display:none}
  .inner{padding:36px 5vw 55px}
  .nav-arrow{width:36px;height:36px}
}
</style>
</head>
<body>
<div class="deck" id="deck">
<div class="pbar" id="pbar" style="width:7.69%"></div>
<div class="ticker"><div class="ticker-track" id="tickerTrack"></div></div>

<!-- ON-SCREEN NAV BUTTONS -->
<button class="nav-arrow prev" id="btnPrev" aria-label="Previous Slide">
  <svg viewBox="0 0 24 24"><path d="M15 18l-6-6 6-6"></path></svg>
</button>
<button class="nav-arrow next" id="btnNext" aria-label="Next Slide">
  <svg viewBox="0 0 24 24"><path d="M9 18l6-6-6-6"></path></svg>
</button>

<!-- SLIDE 1 CINEMATIC -->
<section class="slide hero s1 active">
<div class="bgimg"></div>
<div class="inner">
<img alt="SIHL" class="cine-logo" src="data:image/png;base64,__LOGO_B64__">
<div class="cine-kicker">EXPO CLIENT SESSION · SHAH INVESTOR\'S HOME LTD.</div>
<div class="cine-line1">FROM STRATEGY</div>
<div class="cine-line2">TO AUTOMATED</div>
<div class="cine-line3">EXECUTION</div>
<div class="cine-rule"></div>
<div class="cine-sub">Turning Trading Ideas into Rules, Signals, Risk Controls and Real-Time Execution</div>
<div class="cine-badges">
  <span class="c-badge">ALGORITHMIC TRADING</span>
  <span class="c-badge">FINANCIAL MARKETS</span>
  <span class="c-badge">SYSTEMATIC EXECUTION</span>
</div>
</div>
<div class="candles">
<div class="cnd up u1"></div><div class="cnd up u2"></div>
<div class="cnd dn d1"></div><div class="cnd up u3"></div>
<div class="cnd up u4"></div><div class="cnd dn d2"></div>
<div class="cnd up u5"></div><div class="cnd up u6"></div>
</div>
</section>

<!-- SLIDE 2 THE PROBLEM -->
<section class="slide s2">
<div class="inner">
<div class="kick">01 / The Problem</div>
<div class="bigq">MARKETS <span class="grn">DON\'T WAIT.</span></div>
<div class="sline">What Happens When a Trading Idea Has to Make Hundreds of Decisions Without Hesitation?</div>
<div class="narrative-box">
  A trader develops a view. Experience, intuition, pattern recognition, and market judgment come together in a single decision. But markets don\'t pause. They demand consistency at speed, across hundreds of scenarios, simultaneously — with zero hesitation and zero emotion.
</div>
<div class="tri">
<div class="tri-item" onclick="toggleCard(this)">
  <div class="tri-word d">DECISION</div>
  <div class="tri-desc">Every tick demands a critical choice across volatile, fragmented scenarios.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Manual processing hesitates when evaluating multiple market conditions at once. The human brain cannot continuously weigh risk-reward on hundreds of assets simultaneously.</div>
</div>
<div class="tri-item" onclick="toggleCard(this)">
  <div class="tri-word s">SPEED</div>
  <div class="tri-desc">Windows close in milliseconds across electronic order books.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">By the time a manual operator spots an opportunity, calculates size, and keys in an order, the liquidity window has already closed or moved against them.</div>
</div>
<div class="tri-item" onclick="toggleCard(this)">
  <div class="tri-word c">CONSISTENCY</div>
  <div class="tri-desc">Same rules executed every single time without fatigue or emotional bias.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Emotional deviation, fear of pulling the trigger after a loss, and fatigue lead to inconsistent execution. A system enforces exact criteria on every trade.</div>
</div>
</div>
<div class="closing">Can a manual process do all three — <em>every single time?</em></div>
</div>
</section>

<!-- SLIDE 3 THE HUMAN LAYER -->
<section class="slide s3">
<div class="inner">
<div class="kick">02 / The Human Layer</div>
<div class="arch">THE TRADER IS THE <span class="grn">ARCHITECT.</span></div>
<div class="core-banner">
  Algo trading is not about replacing the trader. It is about systemising the trading process — encoding judgment into rules, rules into signals, and signals into disciplined, repeatable execution.
</div>
<div class="stages3">
  <div class="stage-card" onclick="toggleCard(this)">
    <div class="stage-num">01 / STAGE</div>
    <div class="stage-title" style="color:#4a9eff">Develop the Hypothesis</div>
    <div class="stage-desc">Market logic, edge identification, and contextual judgment.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">The trader identifies structural market anomalies, qualitative context, and economic rationale that form the theoretical foundation of the edge.</div>
  </div>
  <div class="stage-card" onclick="toggleCard(this)">
    <div class="stage-num">02 / STAGE</div>
    <div class="stage-title" style="color:#a78bfa">Define the Rules</div>
    <div class="stage-desc">Every condition made explicit, repeatable, and testable.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Transforming qualitative beliefs into rigorous computational parameters: entry thresholds, position sizing models, volatility adjustments, and hard stops.</div>
  </div>
  <div class="stage-card" onclick="toggleCard(this)">
    <div class="stage-num">03 / STAGE</div>
    <div class="stage-title" style="color:#73b62b">Automate Execution</div>
    <div class="stage-desc">Systematic pipeline handles speed, scale, and discipline.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">High-performance engines route orders, manage fills, and ensure strict compliance without emotional friction or execution delay.</div>
  </div>
</div>
<div class="prog-chain">
  <span class="prog-step">Judgement</span>
  <span class="prog-arr">→</span>
  <span class="prog-step">Rules</span>
  <span class="prog-arr">→</span>
  <span class="prog-step">Signals</span>
  <span class="prog-arr">→</span>
  <span class="prog-step">Execution</span>
</div>
<div class="distinction">
  <div class="dist-main">The trader remains the architect. The algorithm is the operator.</div>
  <div class="dist-sub">This distinction is fundamental. Strategy, hypothesis, and market context remain human decisions. What changes is the execution layer: faster, more consistent, auditable, and scale-ready.</div>
</div>
</div>
</section>

<!-- SLIDE 4 WHY NOW -->
<section class="slide s4">
<div class="inner">
<div class="kick">03 / Why Now</div>
<div class="h2">Four forces are changing the market.</div>
<div class="sline">Four structural forces are reshaping how professional market participants operate — and why systematic approaches are no longer optional.</div>
<div class="forces">
<div class="force" onclick="toggleCard(this)">
  <div class="f-icon"><svg viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"></ellipse><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path></svg></div>
  <div class="f-word">MORE MARKET DATA</div>
  <div class="f-line">Real-time feeds, alternative data sources, and global market access.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Information landscape has expanded beyond what any manual process can reliably absorb and act upon in real time.</div>
</div>
<div class="force" onclick="toggleCard(this)">
  <div class="f-icon"><svg viewBox="0 0 24 24"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg></div>
  <div class="f-word">MORE AUTOMATION</div>
  <div class="f-line">API-based execution, direct market access, and modern infrastructure.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Lower-latency architecture has democratized programmatic trading at both institutional and professional desk levels.</div>
</div>
<div class="force" onclick="toggleCard(this)">
  <div class="f-icon"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"></circle><path d="M12 1v4m0 14v4M4.22 4.22l2.83 2.83m9.9 9.9l2.83 2.83M1 9h4m14 0h4M4.22 19.78l2.83-2.83m9.9-9.9l2.83-2.83"></path></svg></div>
  <div class="f-word">COMPLEX WORKFLOWS</div>
  <div class="f-line">Quantitative analysis, multi-asset strategies, and dynamic risk.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Cross-market arbitrage and multi-factor portfolios require structured, systematic pipelines — not ad-hoc manual choices.</div>
</div>
<div class="force" onclick="toggleCard(this)">
  <div class="f-icon"><svg viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg></div>
  <div class="f-word">REGULATORY FOCUS</div>
  <div class="f-line">SEBI algorithmic framework effective April 1, 2026.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Establishes formal governance, audit trails, and risk management requirements for firms deploying automated strategies.</div>
</div>
</div>
<div class="conclusion">TRADING IS BECOMING <span class="grn">MORE SYSTEMATIC.</span></div>
<div class="srcnote">Source: SEBI Algorithmic Trading Regulations, 2026</div>
</div>
</section>

<!-- SLIDE 5 WHAT IS AN ALGO -->
<section class="slide s5">
<div class="inner">
<div class="kick">04 / What is an Algo?</div>
<div class="h2" style="margin-bottom:.8vh">Algo Trading ≠ A Robot That Predicts The Market</div>
<div class="def-card">
  <strong>Formal Definition:</strong> Algorithmic trading is the use of predefined computational rules to analyse information, generate trading decisions and/or automate order execution.
</div>
<div class="neq">
  <div class="neq-item" onclick="toggleCard(this)">
    <div class="neq-head red">ALGO ≠ PREDICTION ROBOT</div>
    <div class="neq-body">The system executes rules. It does not forecast future prices or guarantee outcomes.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Algos process conditions deterministically; they react to current data rather than possessing crystal-ball foresight.</div>
  </div>
  <div class="neq-item" onclick="toggleCard(this)">
    <div class="neq-head amb">AUTOMATION ≠ PREDICTION</div>
    <div class="neq-body">Predefined computational rules applied to incoming market information.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">A systematic strategy tests whether current market states satisfy predefined probabilistic parameters.</div>
  </div>
  <div class="neq-item" onclick="toggleCard(this)">
    <div class="neq-head grn">AUTOMATION ≠ RISK REMOVAL</div>
    <div class="neq-body">Market risk remains. Automation enforces discipline — it does not remove uncertainty.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Losses are part of trading. Automation ensures losses strictly conform to sizing limits without emotional doubling-down.</div>
  </div>
</div>
<div class="pipe" id="s5pipe">
<div class="pnode" data-i="0"><h5>Market Data</h5><p>Raw inputs & feeds</p></div>
<div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="pnode" data-i="1"><h5>Strategy Logic</h5><p>Trading hypothesis</p></div>
<div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="pnode" data-i="2"><h5>Decision Rules</h5><p>Explicit conditions</p></div>
<div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="pnode" data-i="3"><h5>Risk Engine</h5><p>Limits & checks</p></div>
<div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="pnode" data-i="4"><h5>Execution</h5><p>Order placed & logged</p></div>
</div>
<div class="pipe-note">Each stage is deterministic, rule-based, and auditable. There is no prediction embedded in the pipeline — only logic applied to information.</div>
</div>
</section>

<!-- SLIDE 6 MYTH MACHINE -->
<section class="slide s6">
<div class="inner">
<div class="kick">05 / Myth Machine</div>
<div class="h2" style="text-align:center;margin-bottom:0.4vh">5 ALGO <span class="grn">MYTHS & REALITIES</span></div>
<div class="sline" style="text-align:center;margin:0 auto 1.2vh">Misconceptions about algorithmic trading are widespread — addressing them directly is essential.</div>
<div class="myth-stage" id="mythStage"></div>
<div class="myth-ctrl" id="mythCtrl">
<button class="m-btn" onclick="prevMyth()">← Prev</button>
<div class="m-dots" id="mythDots"></div>
<button class="m-btn" onclick="nextMyth()">Next →</button>
</div>
<div class="final-punch" id="mythFinal">
  <div class="backtest-quote">“A backtest is evidence about historical assumptions — not a guarantee about the future.”</div>
  <div class="auto-not-magic">AUTOMATION IS <span class="red">NOT MAGIC.</span></div>
</div>
</div>
</section>

<!-- SLIDE 7 IDEA TO STRATEGY -->
<section class="slide s7">
<div class="inner">
<div class="kick">06 / From Idea to Strategy</div>
<div class="h2" style="margin-bottom:.8vh">An Idea Is Not Yet An Algo</div>
<div class="quote-wrap">
  <div class="quote">“Buy pullbacks in an uptrend.”</div>
  <div class="quote-sub">Intuitive. Logical. Directionally sound. But entirely unexecutable by a machine as stated. Every word — buy, pullback, uptrend — conceals a decision that must be made explicit.</div>
</div>
<div class="qgrid6">
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">01 · DECISION</div>
    <div class="qtitle">Define the Trend</div>
    <div class="qdesc">Moving average? Slope? Duration? Which timeframe constitutes a valid trend?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Is it 50 EMA above 200 EMA? Are higher highs confirmed over 20 bars on a 15-minute chart? A computer needs exact mathematics.</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">02 · DECISION</div>
    <div class="qtitle">Define the Pullback</div>
    <div class="qdesc">Percentage retracement? Time-based correction? Volume signature?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Does price retrace 38.2% Fibonacci, test the 20 EMA, or drop for 3 consecutive declining candles with tapering volume?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">03 · DECISION</div>
    <div class="qtitle">Define Confirmation</div>
    <div class="qdesc">What signal triggers entry? Price action, momentum, volume — or a combination?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Do we require a bullish engulfing pattern close, an RSI bounce back above 40, or a tick-level order book bid imbalance?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">04 · DECISION</div>
    <div class="qtitle">Define Risk</div>
    <div class="qdesc">Where is the stop loss? How is position size calculated relative to account risk?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Is stop loss at the recent swing low or 1.5x ATR? Is sizing fixed cash, volatility-parity, or max 1% total portfolio equity risk?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">05 · DECISION</div>
    <div class="qtitle">Define Entry & Exit</div>
    <div class="qdesc">Exact price or order type? Profit target, time-based, or trailing exit?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Do we exit at a 2:1 risk-reward target, trail behind structural pivots, or close the position at market close (time stop)?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">06 · DECISION</div>
    <div class="qtitle">Define Execution</div>
    <div class="qdesc">Market order or limit? What slippage tolerance is acceptable?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Do we cross the spread with an aggressive market order, use passive peg orders, or implement TWAP/VWAP slicing?</div>
  </div>
</div>
<div class="amb">Every ambiguity becomes a decision point. Every decision point must be <span class="grn">explicit</span>.</div>
</div>
</section>

<!-- SLIDE 8 ARCHITECTURE -->
<section class="slide s8">
<div class="inner">
<div class="kick">07 / The Complete Architecture</div>
<div class="h2" style="margin-bottom:0.4vh">From Strategy to Automated Execution: <span class="grn">Seven Stages</span></div>
<div class="sline">The complete architecture of a systematic trading system — seven interconnected components, each essential, none optional.</div>
<div class="arch-flow" id="archFlow">
<div class="arch-row">
<div class="anode" data-i="0" onclick="toggleCard(this)">
  <h5>Strategy</h5><p>Hypothesis, market logic, repeatable edge</p>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">The economic and probabilistic foundation everything is built upon.</div>
</div>
<div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="anode" data-i="1" onclick="toggleCard(this)">
  <h5>Data</h5><p>Quality, timestamps, validation, clean sourcing</p>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Survivorship-bias-free historical data and low-latency live tick feeds.</div>
</div>
<div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="anode" data-i="2" onclick="toggleCard(this)">
  <h5>Rules</h5><p>Objective, repeatable, testable logic</p>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Eliminating subjective discretion with unambiguous boolean conditions.</div>
</div>
</div>
<div class="aarrow rot" style="align-self:flex-end;margin-right:70px"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="arch-row">
<div class="anode" data-i="6" onclick="toggleCard(this)">
  <h5>Monitoring</h5><p>PnL tracking, errors, reconciliation, alerts</p>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Live risk surveillance, heartbeat checks, and broker reconciliation.</div>
</div>
<div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" style="transform:rotate(180deg)" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="anode" data-i="5" onclick="toggleCard(this)">
  <h5>Execution</h5><p>API routing, fill management, slippage control</p>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Direct market access, intelligent order routing, and queue optimization.</div>
</div>
<div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" style="transform:rotate(180deg)" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="anode" data-i="4" onclick="toggleCard(this)">
  <h5>Signal</h5><p>Entry/exit triggers, filters & confirmation</p>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Deterministic trigger firing and regime filters preventing false signals.</div>
</div>
<div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" style="transform:rotate(180deg)" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
<div class="anode" data-i="3" onclick="toggleCard(this)">
  <h5>Risk</h5><p>Position sizing, stops, drawdown controls</p>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Automatic portfolio exposure caps and circuit-breaker liquidation.</div>
</div>
</div>
</div>
<div class="loop-note">Systematic Trading Is a <span class="grn">LOOP</span> — Not a One-Time Setup.</div>
</div>
</section>

<!-- SLIDE 9 HARD PART -->
<section class="slide s9">
<div class="inner">
<div class="kick">08 / The Hard Part</div>
<div class="h2">The Hardest Part Isn\'t Writing The <span style="color:#ef4444">Code.</span></div>
<div class="insight-banner">
  <strong>The Core Insight:</strong> Most firms approach algo trading as a technology problem. In practice, it is a process definition problem. Most automation problems start with an ambiguous trading process — not with the programming language. Getting the code right is achievable in weeks; getting strategy, data, and risk right takes sustained effort.
</div>
<div class="split">
<div class="half code">
<h4>CODE</h4>
<p>Implements the logic.<br>Necessary, not sufficient.<br>Achievable in weeks.</p>
</div>
<div class="vs-mid">VS</div>
<div class="half proc">
<h4>PROCESS</h4>
<p>Defines the system.<br>The real edge lives here.<br>Makes automation reliable.</p>
</div>
</div>
<div class="chips6">
  <div class="chip" onclick="toggleCard(this)">
    <strong>Strategy Definition</strong>Logic repeatable & testable as rules?
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Ensuring the edge is statistically sound and not curve-fitted to a narrow historical window.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Data Quality</strong>Survivorship-bias-free & validated data
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Properly timestamped, dividend/split adjusted data is non-negotiable. Garbage in, garbage out.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Risk Framework</strong>Automated sizing & drawdown caps
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Hardcoded rules that limit correlation, overnight risk, and maximum daily portfolio drawdowns.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Signal Engineering</strong>Precise entry & exit trigger logic
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Translating conceptual ideas into unambiguous machine instructions that execute without latency.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Execution Design</strong>Slippage, partial fills & impact control
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Accounting for spread costs, market impact on illiquid books, and broker API throttling.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Ongoing Monitoring</strong>Real-time assumption drift detection
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Monitoring live alpha decay and recognizing when market volatility regime breaks historical assumptions.</div>
  </div>
</div>
<div class="hard-punch">Technology enables automation. Process definition makes automation <span class="grn">reliable.</span></div>
</div>
</section>

<!-- SLIDE 10 HUMAN+MACHINE -->
<section class="slide s10">
<div class="inner">
<div class="kick">09 / Human + Machine</div>
<div class="h2" style="margin-bottom:0.4vh">The Future Isn\'t Human <span style="color:#ef4444">vs.</span> Machine</div>
<div class="sline" style="margin-bottom:1.2vh">Human Judgement + Machine Consistency = Sustainable Systematic Trading</div>
<div class="hm-wrap">
<div class="hm-col h">
<h3>HUMAN (DECIDES)</h3>
<ul>
<li onclick="toggleCard(this)">
  <strong>Strategy & Hypothesis</strong><span>Market context, edge identification, and driving logic.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Human intuition spots macroeconomic shifts, structural reforms, and emerging narrative catalysts.</div>
</li>
<li onclick="toggleCard(this)">
  <strong>Research & Assumptions</strong><span>What the strategy assumes about markets and behaviour.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Rigorous verification of hypothesis validity across changing structural volatility regimes.</div>
</li>
<li onclick="toggleCard(this)">
  <strong>Governance & Oversight</strong><span>Setting boundaries and maintaining accountability.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Establishing risk budgets, compliance guidelines, and institutional stress-test scenarios.</div>
</li>
<li onclick="toggleCard(this)">
  <strong>Adapt or Stop</strong><span>Deciding when market regimes change and when to retire.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Knowing when alpha has evaporated due to crowding and having the wisdom to pause the model.</div>
</li>
</ul>
</div>
<div class="hm-mid">
<div class="hm-link"></div>
<div class="hm-word">Partnership</div>
<div class="hm-link"></div>
</div>
<div class="hm-col m">
<h3>MACHINE (EXECUTES)</h3>
<ul>
<li onclick="toggleCard(this)">
  <strong>Data Processing</strong><span>Real-time ingestion, rule evaluation, and computation.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Screening thousands of symbols per millisecond without lagging or dropping ticks.</div>
</li>
<li onclick="toggleCard(this)">
  <strong>Signal Generation</strong><span>Position sizing & trigger execution with zero emotion.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Pure deterministic calculation of order quantities based on hardcoded risk rules.</div>
</li>
<li onclick="toggleCard(this)">
  <strong>Order Execution</strong><span>Millisecond order routing, fill management, and logging.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Sub-millisecond API communication minimizing market impact and adverse selection.</div>
</li>
<li onclick="toggleCard(this)">
  <strong>Consistency at Scale</strong><span>Identical logic applied across all assets and sessions.</span>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Executing the 1000th trade of the month with the exact same discipline as the 1st.</div>
</li>
</ul>
</div>
</div>
<div class="hm-lines">
<div class="hm-line"><span class="blu">Partnership is the model. The human defines what to do.</span></div>
<div class="hm-line"><span class="grn">The machine ensures it is done exactly, every time.</span></div>
</div>
</div>
</section>

<!-- SLIDE 11 CLIENT VALUE -->
<section class="slide s11">
<div class="inner">
<div class="kick">10 / Client Value</div>
<div class="h2">What Clients Actually <span class="grn">Gain</span> From Automation</div>
<div class="sline">Automation addresses specific, measurable gaps in manual trading processes — delivering genuine operational advantages.</div>
<div class="val-grid">
<div class="val" onclick="toggleCard(this)">
  <div class="val-word">CONSISTENCY</div>
  <div class="val-sub">Execute the same logic every time, without emotion, fatigue, or deviation.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">No missed setups due to distraction; zero deviation from backtested parameters.</div>
</div>
<div class="val" onclick="toggleCard(this)">
  <div class="val-word">SPEED</div>
  <div class="val-sub">React to market conditions in milliseconds — not minutes — without hesitation.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Capture fleeting liquidity opportunities before price discovery shifts against you.</div>
</div>
<div class="val" onclick="toggleCard(this)">
  <div class="val-word">SCALABILITY</div>
  <div class="val-sub">Run the same strategy across multiple assets, timeframes, or accounts simultaneously.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Scale capital seamlessly across multi-broker environments with centralized routing.</div>
</div>
<div class="val" onclick="toggleCard(this)">
  <div class="val-word">RISK DISCIPLINE</div>
  <div class="val-sub">Apply position sizing and stop losses automatically, without exception or override.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Protect portfolio equity against catastrophic outlier events with non-negotiable stops.</div>
</div>
<div class="val" onclick="toggleCard(this)">
  <div class="val-word">AUDITABILITY</div>
  <div class="val-sub">Every decision and trade is logged, traceable, and explainable for full compliance.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Time-stamped audit logs meeting institutional governance and SEBI regulatory standards.</div>
</div>
<div class="val" onclick="toggleCard(this)">
  <div class="val-word">EFFICIENCY</div>
  <div class="val-sub">Reduce manual work, execution errors, and operational overhead across lifecycle.</div>
  <div class="exp-btn">+ Details</div>
  <div class="exp-detail">Eliminate manual fat-finger typos, delayed order entries, and operational chaos.</div>
</div>
</div>
<div class="val-final">AUTOMATION IMPROVES THE <span class="grn">EXECUTION PROCESS.</span></div>
<div class="val-note">It does not guarantee investment performance. Market risk remains present in all strategies.</div>
</div>
</section>

<!-- SLIDE 12 CLIENT QUESTIONS -->
<section class="slide s12">
<div class="inner">
<div class="kick">11 / Client Questions</div>
<div class="h2">Before You Trust Any Algo, <span class="grn">Ask These Four Questions.</span></div>
<div class="sline">Address the natural governance, operational, and structural concerns of a professional market participant.</div>
<div class="q-list">
<div class="q-item" onclick="toggleCard(this)">
  <div class="q-num">01</div>
  <div class="q-content">
    <div class="q-text">What creates the signal?</div>
    <div class="q-subtext">Is the underlying market logic transparent, repeatable, and statistically grounded?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">A legitimate strategy can be articulated in clear economic terms without hiding behind black-box mystique.</div>
  </div>
</div>
<div class="q-item" onclick="toggleCard(this)">
  <div class="q-num">02</div>
  <div class="q-content">
    <div class="q-text">What data drives it?</div>
    <div class="q-subtext">Is data validated, properly timestamped, and survivorship-bias free across regimes?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Poor data leads to phantom backtest profits that collapse instantly in live market conditions.</div>
  </div>
</div>
<div class="q-item" onclick="toggleCard(this)">
  <div class="q-num">03</div>
  <div class="q-content">
    <div class="q-text">What happens when it is wrong?</div>
    <div class="q-subtext">Are position sizing, stop losses, exposure limits, and drawdown controls hardcoded?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">The true test of an algo is risk management when trades fail, not its performance in favorable bull runs.</div>
  </div>
</div>
<div class="q-item" onclick="toggleCard(this)">
  <div class="q-num">04</div>
  <div class="q-content">
    <div class="q-text">How is execution controlled?</div>
    <div class="q-subtext">How does the engine handle latency, partial fills, slippage limits, and market impact?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Real institutional returns depend heavily on execution efficiency and smart queue prioritization.</div>
  </div>
</div>
</div>
<div class="q-final">A GOOD SYSTEM SHOULD BE <span class="grn">EXPLAINABLE & AUDITABLE.</span></div>
</div>
</section>

<!-- SLIDE 13 TAKEAWAY -->
<section class="slide s13">
<div class="inner">
<div class="tk-line1">DON\'T AUTOMATE THE TRADE.</div>
<div class="tk-line2">AUTOMATE THE PROCESS.</div>
<div class="tk-rule"></div>
<div class="tk-chain" id="s13chain">
<span class="tk-step" data-step="0">Strategy</span><span class="tk-arr" data-arr="0">→</span>
<span class="tk-step" data-step="1">Data</span><span class="tk-arr" data-arr="1">→</span>
<span class="tk-step" data-step="2">Rules</span><span class="tk-arr" data-arr="2">→</span>
<span class="tk-step" data-step="3">Risk</span><span class="tk-arr" data-arr="3">→</span>
<span class="tk-step" data-step="4">Signal</span><span class="tk-arr" data-arr="4">→</span>
<span class="tk-step" data-step="5">Execution</span>
</div>
<img alt="SIHL" class="tk-logo" src="data:image/png;base64,__LOGO_B64__">
<div class="tk-brand">FROM STRATEGY TO AUTOMATED EXECUTION</div>
</div>
</section>

</div>

<!-- BOTTOM FOOTER -->
<div class="footer">
<div class="f-brand">
<img alt="SIHL" src="data:image/png;base64,__LOGO_B64__">
<span>Execution Architecture</span>
</div>
<div class="f-mid" id="fmid">EXPO CLIENT SESSION</div>
<div class="f-right">
<span>SIHL RESEARCH</span>
<span>FINBRIDGE EXPO 2026</span>
<span>SEBI COMPLIANT</span>
</div>
</div>

<!-- SLIDE COUNTER & DOTS -->
<div class="scounter">
<span class="cur" id="cnum">01</span>
<span class="sep"></span>
<span>13</span>
</div>
<div class="ndots" id="ndots"></div>
<div class="shint">USE ARROW KEYS OR SWIPE</div>

<script>
/* PRESENTATION CONTROLLER */
var slides = document.querySelectorAll('.slide');
var ndots = document.getElementById('ndots');
var pbar = document.getElementById('pbar');
var cnum = document.getElementById('cnum');
var fmid = document.getElementById('fmid');
var current = 0;

var tks = ['STRATEGY → EXECUTION','DATA → RISK → DISCIPLINE','EXPO 2026','SIHL','ALGORITHMIC TRADING','PROCESS OVER PREDICTION','CONSISTENCY & SPEED','SEBI 2026 READY'];
var th = '';
for (var i = 0; i < tks.length; i++) th += '<span class="tk">' + tks[i] + '</span>';
document.getElementById('tickerTrack').innerHTML = th + th;

var titles = [
  'EXPO CLIENT SESSION',
  '01 / THE PROBLEM',
  '02 / THE HUMAN LAYER',
  '03 / WHY NOW',
  '04 / WHAT IS AN ALGO',
  '05 / MYTH MACHINE',
  '06 / IDEA TO STRATEGY',
  '07 / ARCHITECTURE',
  '08 / THE HARD PART',
  '09 / HUMAN + MACHINE',
  '10 / CLIENT VALUE',
  '11 / CLIENT QUESTIONS',
  '12 / THE TAKEAWAY'
];

for (var i = 0; i < slides.length; i++) {
  var d = document.createElement('button');
  d.className = 'ndot' + (i === 0 ? ' on' : '');
  d.setAttribute('data-i', i);
  d.setAttribute('aria-label', 'Go to slide ' + (i + 1));
  d.onclick = function() {
    go(parseInt(this.getAttribute('data-i')));
  };
  ndots.appendChild(d);
}

function go(n) {
  if (n === current) return;
  slides[current].classList.remove('active');
  current = (n + slides.length) % slides.length;
  slides[current].classList.add('active');
  var ds = ndots.children;
  for (var i = 0; i < ds.length; i++) {
    ds[i].classList.toggle('on', i === current);
  }
  pbar.style.width = ((current + 1) / slides.length * 100) + '%';
  cnum.textContent = String(current + 1).padStart(2, '0');
  fmid.textContent = titles[current];
  if (current === 5) resetMyth();
  if (current === 4) startPipe();
  if (current === 7) startArch();
  if (current === 12) animateChain();
}

function next() {
  go(current + 1);
}

function prev() {
  go(current - 1);
}

document.getElementById('btnNext').addEventListener('click', function(e) {
  e.stopPropagation();
  next();
});

document.getElementById('btnPrev').addEventListener('click', function(e) {
  e.stopPropagation();
  prev();
});

document.addEventListener('keydown', function(e) {
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown' || e.key === 'Enter') {
    e.preventDefault();
    next();
  }
  if (e.key === 'ArrowLeft' || e.key === 'PageUp' || e.key === 'Backspace') {
    e.preventDefault();
    prev();
  }
});

var tx = 0;
document.addEventListener('touchstart', function(e) {
  tx = e.changedTouches[0].screenX;
}, { passive: true });

document.addEventListener('touchend', function(e) {
  var d = tx - e.changedTouches[0].screenX;
  if (Math.abs(d) > 40) {
    if (d > 0) next();
    else prev();
  }
}, { passive: true });

document.querySelector('.deck').addEventListener('click', function(e) {
  if (e.target.closest('button') || e.target.closest('.anode') || e.target.closest('.pnode') || e.target.closest('.qcard') || e.target.closest('.m-btn') || e.target.closest('.m-dot') || e.target.closest('.nav-arrow') || e.target.closest('.force') || e.target.closest('.tri-item') || e.target.closest('.stage-card') || e.target.closest('.neq-item') || e.target.closest('.chip') || e.target.closest('.val') || e.target.closest('.q-item') || e.target.closest('li') || e.target.closest('.exp-btn')) {
    return;
  }
  next();
});

/* TOGGLE CARD EXPANSION */
function toggleCard(el) {
  var wasExpanded = el.classList.contains('expanded');
  el.classList.toggle('expanded');
  var btn = el.querySelector('.exp-btn');
  if (btn) {
    btn.textContent = wasExpanded ? '+ Details' : '− Collapse';
  }
}

/* S5 PIPELINE */
var pipeNodes = document.querySelectorAll('#s5pipe .pnode');
var pipeTimer = null;
function startPipe() {
  if (pipeTimer) clearInterval(pipeTimer);
  for (var i = 0; i < pipeNodes.length; i++) pipeNodes[i].classList.remove('lit');
  var i = 0;
  pipeTimer = setInterval(function() {
    for (var j = 0; j < pipeNodes.length; j++) pipeNodes[j].classList.remove('lit');
    if (i < pipeNodes.length) {
      pipeNodes[i].classList.add('lit');
      i++;
    } else {
      i = 0;
    }
  }, 600);
}

/* S6 MYTH MACHINE */
var myths = [
  { n: 'MYTH 01', claim: 'ALGO = GUARANTEED PROFIT', type: 'myth', sub: 'Automation cannot eliminate market risk. Markets remain inherently uncertain, and losses are possible in any strategy.' },
  { n: 'MYTH 02', claim: 'ALGO = HIGH-FREQUENCY ONLY', type: 'myth', sub: 'Algorithmic approaches work at any timeframe and any scale — from intraday scalping to multi-week swing strategies.' },
  { n: 'MYTH 03', claim: 'ALGO = MUST USE AI', type: 'myth', sub: 'Algo trading uses rules. Machine learning is one optional tool, not a prerequisite or a requirement.' },
  { n: 'MYTH 04', claim: 'DEPLOY ONCE AND FORGET', type: 'myth', sub: 'All algos require continuous monitoring, review, and adaptation as underlying market volatility regimes evolve.' },
  { n: 'MYTH 05', claim: 'CODE = THE STRATEGY', type: 'myth', sub: 'Code is merely the implementation. Strategy is the logic. Without sound logic, the best code produces poor results.' }
];

var realities = [
  { n: 'REALITY 01', claim: 'ALGO = SYSTEMATIC PROCESS', type: 'real', sub: 'A systematic process enforces discipline and manages risk. Losses are accepted as a statistical cost of trading.' },
  { n: 'REALITY 02', claim: 'ANY TIMEFRAME & SCALE', type: 'real', sub: 'Whether rebalancing a monthly portfolio or trading intraday momentum, systematic execution delivers consistency.' },
  { n: 'REALITY 03', claim: 'RULES COME FIRST', type: 'real', sub: 'Clear, testable, and deterministic rules form the bedrock of sustainable systematic trading — complexity is not an edge.' },
  { n: 'REALITY 04', claim: 'CONTINUOUS MONITORING REQUIRED', type: 'real', sub: 'Live monitoring, position reconciliation, and risk surveillance are non-negotiable operational requirements.' },
  { n: 'REALITY 05', claim: 'STRATEGY DEFINES THE EDGE', type: 'real', sub: 'The edge lives in domain expertise, market hypothesis, and risk architecture — software simply executes the intent.' }
];

var mythIdx = 0;
var mythPhase = 0;
var mythTimer = null;

function buildMyth() {
  var stage = document.getElementById('mythStage');
  var html = '';
  for (var i = 0; i < myths.length; i++) {
    html += '<div class="myth-card-x" data-i="' + i + '">';
    html += '<div class="myth-head"><div class="myth-num">' + myths[i].n + '</div>';
    html += '<div class="myth-claim">' + myths[i].claim + '</div>';
    html += '<div class="stamp myth">MYTH</div>';
    html += '<div class="myth-sub">' + myths[i].sub + '</div></div></div>';
    
    html += '<div class="myth-card-x" data-r="' + i + '">';
    html += '<div class="myth-head"><div class="myth-num" style="color:#73b62b">' + realities[i].n + '</div>';
    html += '<div class="myth-claim" style="color:#73b62b">' + realities[i].claim + '</div>';
    html += '<div class="stamp real">REALITY</div>';
    html += '<div class="myth-sub">' + realities[i].sub + '</div></div></div>';
  }
  stage.innerHTML = html;
  var dots = document.getElementById('mythDots');
  dots.innerHTML = '';
  for (var i = 0; i < myths.length; i++) {
    var d = document.createElement('div');
    d.className = 'm-dot' + (i === 0 ? ' on' : '');
    d.setAttribute('data-i', i);
    d.onclick = function() {
      jumpMyth(parseInt(this.getAttribute('data-i')));
    };
    dots.appendChild(d);
  }
}

function showMyth(i, phase) {
  var cards = document.querySelectorAll('.myth-card-x');
  for (var j = 0; j < cards.length; j++) cards[j].classList.remove('show');
  if (phase === 0) {
    var m = document.querySelector('.myth-card-x[data-i="' + i + '"]');
    if (m) m.classList.add('show');
  } else {
    var r = document.querySelector('.myth-card-x[data-r="' + i + '"]');
    if (r) r.classList.add('show');
  }
  var dots = document.getElementById('mythDots').children;
  for (var j = 0; j < dots.length; j++) dots[j].classList.toggle('on', j === i);
}

function resetMyth() {
  mythIdx = 0;
  mythPhase = 0;
  document.getElementById('mythCtrl').style.display = 'flex';
  document.getElementById('mythFinal').classList.remove('show');
  buildMyth();
  showMyth(0, 0);
  startMythTimer();
}

function startMythTimer() {
  if (mythTimer) clearInterval(mythTimer);
  mythTimer = setInterval(function() {
    mythPhase++;
    if (mythPhase > 1) {
      mythPhase = 0;
      mythIdx++;
    }
    if (mythIdx >= myths.length) {
      clearInterval(mythTimer);
      document.getElementById('mythCtrl').style.display = 'none';
      var cards = document.querySelectorAll('.myth-card-x');
      for (var j = 0; j < cards.length; j++) cards[j].classList.remove('show');
      document.getElementById('mythFinal').classList.add('show');
      return;
    }
    showMyth(mythIdx, mythPhase);
  }, 2600);
}

function nextMyth() {
  if (mythTimer) clearInterval(mythTimer);
  mythPhase++;
  if (mythPhase > 1) {
    mythPhase = 0;
    mythIdx++;
  }
  if (mythIdx >= myths.length) {
    document.getElementById('mythCtrl').style.display = 'none';
    var cards = document.querySelectorAll('.myth-card-x');
    for (var j = 0; j < cards.length; j++) cards[j].classList.remove('show');
    document.getElementById('mythFinal').classList.add('show');
    return;
  }
  showMyth(mythIdx, mythPhase);
  startMythTimer();
}

function prevMyth() {
  if (mythTimer) clearInterval(mythTimer);
  mythPhase--;
  if (mythPhase < 0) {
    mythPhase = 1;
    mythIdx--;
  }
  if (mythIdx < 0) mythIdx = 0;
  document.getElementById('mythCtrl').style.display = 'flex';
  document.getElementById('mythFinal').classList.remove('show');
  showMyth(mythIdx, mythPhase);
  startMythTimer();
}

function jumpMyth(i) {
  if (mythTimer) clearInterval(mythTimer);
  mythIdx = i;
  mythPhase = 0;
  document.getElementById('mythCtrl').style.display = 'flex';
  document.getElementById('mythFinal').classList.remove('show');
  showMyth(i, 0);
  startMythTimer();
}

/* S8 ARCHITECTURE */
var archNodes = document.querySelectorAll('#archFlow .anode');
var archTimer = null;
function startArch() {
  if (archTimer) clearInterval(archTimer);
  for (var i = 0; i < archNodes.length; i++) archNodes[i].classList.remove('lit');
  var order = [0, 1, 2, 3, 4, 5, 6];
  var i = 0;
  archTimer = setInterval(function() {
    for (var j = 0; j < archNodes.length; j++) archNodes[j].classList.remove('lit');
    if (i < order.length) {
      var node = document.querySelector('#archFlow .anode[data-i="' + order[i] + '"]');
      if (node) node.classList.add('lit');
      i++;
    } else {
      i = 0;
    }
  }, 500);
}

/* S13 CHAIN CASCADE ANIMATION */
function animateChain() {
  var steps = document.querySelectorAll('#s13chain .tk-step');
  var arrs = document.querySelectorAll('#s13chain .tk-arr');
  for (var i = 0; i < steps.length; i++) {
    steps[i].style.opacity = '0';
    steps[i].style.transform = 'scale(0.8)';
  }
  for (var i = 0; i < arrs.length; i++) {
    arrs[i].style.opacity = '0';
  }
  steps.forEach(function(step, idx) {
    setTimeout(function() {
      step.style.opacity = '1';
      step.style.transform = 'scale(1)';
      if (idx > 0 && arrs[idx - 1]) {
        arrs[idx - 1].style.opacity = '1';
      }
    }, 400 + idx * 300);
  });
}

/* INITIALIZATION */
buildMyth();
</script>
</body>
</html>
'''

# Replace placeholders
final_html = html_content.replace('__LOGO_B64__', LOGO_B64).replace('__BG_B64__', BG_B64)

with open(r'e:\FINBRIDGE EXPO\SIHL_Cinematic_Presentation.html', 'w', encoding='utf-8') as f:
    f.write(final_html)

print('Generated SIHL_Cinematic_Presentation.html successfully. Size:', len(final_html))

