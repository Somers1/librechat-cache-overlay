const B = '/app/node_modules/@librechat/agents/dist/cjs';
const { addBedrockCacheControl } = require(`${B}/messages/cache.cjs`);
const { convertToConverseMessages } = require(`${B}/llm/bedrock/utils/message_inputs.cjs`);
const { HumanMessage, AIMessage, ToolMessage, SystemMessage } = require('@langchain/core/messages');

// Two-point scheme: ONE 1h cache point on the system field (caches tools+system),
// ONE 5m rolling point on the last message. No toolConfig point.
let failures = 0;
function check(name, cond, detail) {
    console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
    if (!cond) failures++;
}
const pts = (m) => (Array.isArray(m.content) ? m.content.filter((b) => b && b.cachePoint) : []);

function convo(lastKind) {
    const base = [
        new SystemMessage('static system instructions ' + 'policy '.repeat(50)),
        new HumanMessage('whats happening with the Smith loan'),
        new AIMessage({ content: [{ type: 'text', text: 'checking' }], tool_calls: [{ id: 't1', name: 'search', args: {} }] }),
        new ToolMessage({ tool_call_id: 't1', name: 'search', content: [{ type: 'text', text: 'LOAN ROWS '.repeat(20) }] }),
    ];
    if (lastKind === 'user') base.push(new AIMessage({ content: [{ type: 'text', text: 'done' }] }), new HumanMessage('and the rate?'));
    return base;
}

// Case 1: last message is a TOOL result (in-loop)
const out = addBedrockCacheControl(convo('tool'));
const last = out[out.length - 1];
check('only the LAST message carries a cache point', out.slice(0, -1).every((m) => pts(m).length === 0));
check('last message has exactly ONE 5m rolling point', pts(last).length === 1 && pts(last)[0].cachePoint.ttl === '5m');

const { converseSystem, converseMessages } = convertToConverseMessages(out);
const sysPts = converseSystem.filter((b) => b && b.cachePoint);
check('system field has ONE 1h cache point', sysPts.length === 1 && sysPts[0].cachePoint.ttl === '1h');
check('system cache point is LAST in system array (covers tools+system)', !!converseSystem[converseSystem.length - 1].cachePoint);
const tr = converseMessages.find((m) => Array.isArray(m.content) && m.content.some((b) => b.toolResult?.toolUseId === 't1'));
const nested = (tr.content.find((b) => b.toolResult).toolResult.content || []).some((b) => b && b.cachePoint);
check('rolling point hoisted OUT of toolResult.content', !nested);
check('rolling point present as sibling of toolResult', tr.content.some((b) => b && b.cachePoint));
const totalConverse = sysPts.length + converseMessages.reduce((n, m) => n + pts(m).length, 0);
check('TOTAL cache points = 2 (1 system 1h + 1 rolling 5m)', totalConverse === 2, `total=${totalConverse}`);

// Case 2: last message is a USER message (turn boundary)
const out2 = addBedrockCacheControl(convo('user'));
const last2 = out2[out2.length - 1];
check('turn-boundary: rolling point on the final user message (5m)', last2.getType() === 'human' && pts(last2).length === 1 && pts(last2)[0].cachePoint.ttl === '5m');
check('turn-boundary: still only one message points', out2.filter((m) => pts(m).length > 0).length === 1);

console.log(failures === 0 ? '\nALL PASS' : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);
