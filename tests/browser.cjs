// Exercise the course comparison page in a separate headless Chrome profile.
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {pathToFileURL} = require('node:url');
const wait = ms => new Promise(resolve => setTimeout(resolve,ms));
const root = path.resolve(process.argv[2]);
const profile = fs.mkdtempSync(path.join(root,'.runtime','qa-'));
const url = pathToFileURL(path.join(root,'START_HERE.html')).href;
const child = spawn(process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  ['--headless=new','--disable-background-networking','--no-first-run','--no-default-browser-check',
   '--remote-debugging-port=0','--user-data-dir='+profile,url],{windowsHide:true,stdio:'ignore'});
async function until(fn){
  for(let i=0;i<150;i++){const v=await fn();if(v)return v;await wait(100)}
  throw Error('Browser check timed out');
}
(async()=>{
  const portFile=path.join(profile,'DevToolsActivePort');
  const port=await until(()=>fs.existsSync(portFile)&&fs.readFileSync(portFile,'utf8').split('\n')[0]);
  const page=await until(async()=>(await (await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(t=>t.url===url));
  const socket=new WebSocket(page.webSocketDebuggerUrl);
  await new Promise(resolve=>socket.onopen=resolve);
  let id=0;
  const call=(method,params={})=>new Promise((resolve,reject)=>{
    const n=++id;
    socket.onmessage=e=>{const msg=JSON.parse(e.data);if(msg.id===n)msg.error?reject(msg.error):resolve(msg.result)};
    socket.send(JSON.stringify({id:n,method,params}));
  });
  const js=async expression=>{
    const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));
    return r.result.value;
  };
  await until(()=>js('v.readyState>=2 && v.videoWidth===960'));
  for(const key of ['192','194']){
    await js("el('clip').value='"+key+"';select()");
    await until(()=>js("v.readyState>=2 && v.currentSrc.includes('/"+key+"/')"));
    assert.equal(await js('v.duration'),12);
    await js("el('play').click()");
    await until(()=>js('i>2'));
    await js("v.pause();seek(0);el('next').click()");
    assert.equal(await js('i'),1);
    for(const method of ['generic','fine_tuned','threshold','tracked']){
      await js("el('method').value='"+method+"';update();el('error').click()");
      assert.equal(await js('distance(data.points[i])>20'),true);
      assert.equal(await js("el('rows').children.length"),4);
    }
    await js("el('truth').click();seek(299)");
    await until(()=>js('!v.seeking'));
    assert.equal(await js('i'),299);
    console.log(key,'playback, seek, methods and overlay passed');
  }
  assert.equal(await js("document.images[0].naturalWidth>0"),true);
  await call('Browser.close');socket.close();
})().catch(error=>{console.error(error);child.kill();process.exitCode=1});
