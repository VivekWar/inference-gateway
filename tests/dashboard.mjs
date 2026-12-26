// Exercise the embedded client logic against a running make serve process.
// Uses a minimal DOM substitute, no browser or external packages required.
import assert from 'node:assert/strict';
import vm from 'node:vm';
const request=path=>fetch('http://127.0.0.1:8090'+path)
const html=await (await request('/')).text()
const nodes=new Map([...html.matchAll(/ id="([^"]+)"/g)].map(([,id])=>[id,{textContent:'',style:{},setAttribute(k,v){this[k]=v}}]))
const document={getElementById:id=>nodes.get(id)}
const get=document.getElementById
let again;
const ctx=vm.createContext({document,TextDecoderStream,performance,fetch:(url,options)=>fetch('http://127.0.0.1:8090'+url,options),setTimeout:fn=>{again=fn}})
vm.runInContext(html.split('<script>')[1].split('</script>')[0],ctx)
for(let i=0;!again && i<100;i++)await new Promise(resolve=>setTimeout(resolve,20))
assert.match(get('health').textContent,/Connected/)
get('prompt').value='Explain in one sentence why the sky looks blue.'
get('priority').value='interactive'
get('count').value='8'
const initial=(await (await request('/engine-stats')).json()).reused_tokens
const task=get('test').onsubmit({preventDefault(){}})
let maxQueued=0
for(let i=0;i<40&&get('run').disabled;i++){
 await again()
 const queued=Number(get('queues').textContent.split(' / ')[0])
 maxQueued=Math.max(queued,maxQueued)
 await new Promise(resolve=>setTimeout(resolve,50))
}
await task
await again()
const stats=await (await request('/engine-stats')).json()
console.log(get('log').textContent, {maxQueued,stats})
assert.match(get('log').textContent,/8 \/ 8 completed/)
assert.ok(get('output').textContent.length>0)
assert.ok(maxQueued>0)
assert.ok(stats.reused_tokens>initial)
assert.equal(stats.active_pages,0)
assert.ok(!get('run').disabled)
