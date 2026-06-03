'use strict';

var crypto = require('crypto');
var messages = require('@langchain/core/messages');
var _enum = require('../common/enum.cjs');
var langchain = require('./langchain.cjs');

/**
 * Deep clones a message's content to prevent mutation of the original.
 */
function deepCloneContent(content) {
    if (typeof content === 'string') {
        return content;
    }
    if (Array.isArray(content)) {
        return content.map((block) => ({ ...block }));
    }
    return content;
}
/**
 * Clones a message with new content. For LangChain BaseMessage instances,
 * constructs a proper class instance so that `instanceof` checks are preserved
 * in downstream code (e.g., ensureThinkingBlockInMessages).
 * For plain objects (AnthropicMessage), uses object spread.
 */
function cloneMessage(message, content) {
    if (message instanceof messages.BaseMessage) {
        const baseParams = {
            content: langchain.toLangChainContent(content),
            additional_kwargs: { ...message.additional_kwargs },
            response_metadata: { ...message.response_metadata },
            id: message.id,
            name: message.name,
        };
        const msgType = message.getType();
        switch (msgType) {
            case 'ai':
                return new messages.AIMessage({
                    ...baseParams,
                    tool_calls: message.tool_calls,
                });
            case 'human':
                return new messages.HumanMessage(baseParams);
            case 'system':
                return new messages.SystemMessage(baseParams);
            case 'tool':
                return new messages.ToolMessage({
                    ...baseParams,
                    tool_call_id: message.tool_call_id,
                });
        }
    }
    const { lc_kwargs: _lc_kwargs, lc_serializable: _lc_serializable, lc_namespace: _lc_namespace, ...rest } = message;
    const cloned = { ...rest, content };
    // LangChain messages don't have a direct 'role' property - derive it from getType()
    if ('getType' in message &&
        typeof message.getType === 'function' &&
        !('role' in cloned)) {
        const msgType = message.getType();
        const roleMap = {
            human: 'user',
            ai: 'assistant',
            system: 'system',
            tool: 'tool',
        };
        cloned.role = roleMap[msgType] || msgType;
    }
    return cloned;
}
function bedrockCacheShapeEnabled() {
    return process.env.BEDROCK_CACHE_LOG === '2';
}
function stableValue(value) {
    if (Array.isArray(value)) {
        return value.map(stableValue);
    }
    if (value && typeof value === 'object') {
        return Object.keys(value).sort().reduce((acc, key) => {
            acc[key] = stableValue(value[key]);
            return acc;
        }, {});
    }
    return value;
}
function stableStringify(value) {
    return JSON.stringify(stableValue(value)) ?? '';
}
function shapeHash(value) {
    return crypto.createHash('sha256').update(stableStringify(value)).digest('hex').slice(0, 16);
}
function shapeBytes(value) {
    return Buffer.byteLength(stableStringify(value));
}
function messageType(message) {
    return 'getType' in message && typeof message.getType === 'function'
        ? message.getType()
        : (typeof message.role === 'string' ? message.role : undefined);
}
function messageSnapshot(message) {
    return {
        type: messageType(message),
        content: message.content,
        tool_call_id: message.tool_call_id,
        tool_calls: message.tool_calls,
    };
}
function blockLabel(block) {
    if (block == null || typeof block !== 'object') {
        return typeof block;
    }
    if ('cachePoint' in block) {
        return `cachePoint:${block.cachePoint?.ttl ?? 'default'}`;
    }
    if ('cache_control' in block) {
        return `anthropicCache:${block.cache_control?.type ?? 'default'}`;
    }
    if ('toolResult' in block) {
        return `toolResult:${block.toolResult?.toolUseId ?? ''}`;
    }
    if ('toolUse' in block) {
        return `toolUse:${block.toolUse?.name ?? ''}:${block.toolUse?.toolUseId ?? ''}`;
    }
    if ('type' in block) {
        return String(block.type);
    }
    return Object.keys(block).sort()[0] ?? 'object';
}
function messageSummary(message, index) {
    const snapshot = messageSnapshot(message);
    const content = message.content;
    return {
        i: index,
        type: snapshot.type,
        blocks: Array.isArray(content) ? content.map(blockLabel) : [`${typeof content}:${String(content ?? '').length}`],
        hash: shapeHash(snapshot),
        bytes: shapeBytes(snapshot),
    };
}
function cachePointLocations(messages) {
    return messages.flatMap((message, messageIndex) => Array.isArray(message.content)
        ? message.content
            .map((block, blockIndex) => ({ block, blockIndex }))
            .filter(({ block }) => block && typeof block === 'object' && 'cachePoint' in block)
            .map(({ block, blockIndex }) => ({
            message: messageIndex,
            block: blockIndex,
            ttl: block.cachePoint?.ttl ?? 'default',
            role: messageType(message),
        }))
        : []);
}
function logBedrockCacheApply(inputMessages, outputMessages) {
    if (!bedrockCacheShapeEnabled()) {
        return;
    }
    const inputSnapshot = inputMessages.map(messageSnapshot);
    const outputSnapshot = outputMessages.map(messageSnapshot);
    console.log(`[bedrock-cache-apply] ${JSON.stringify({
        inputHash: shapeHash(inputSnapshot),
        outputHash: shapeHash(outputSnapshot),
        messageCount: outputMessages.length,
        cachePoints: cachePointLocations(outputMessages),
        messages: outputMessages.map(messageSummary),
    })}`);
}
function stripAnthropicCacheControlFromBlocks(content) {
    let modified = false;
    const strippedContent = content.map((block) => {
        if (!('cache_control' in block)) {
            return block;
        }
        const cloned = { ...block };
        delete cloned.cache_control;
        modified = true;
        return cloned;
    });
    return { content: strippedContent, modified };
}
function sanitizeBedrockSystemMessage(message) {
    const content = message.content;
    if (!Array.isArray(content)) {
        return message;
    }
    const stripped = stripAnthropicCacheControlFromBlocks(content);
    if (!stripped.modified) {
        return message;
    }
    return cloneMessage(message, stripped.content);
}
/**
 * Anthropic API: Adds cache control to the appropriate user messages in the payload.
 * Strips ALL existing cache control (both Anthropic and Bedrock formats) from all messages,
 * then adds fresh cache control to the last 2 user messages in a single backward pass.
 * This ensures we don't accumulate stale cache points across multiple turns.
 * Returns a new array - only clones messages that require modification.
 * @param messages - The array of message objects.
 * @returns - A new array of message objects with cache control added.
 */
function addCacheControl(messages) {
    if (!Array.isArray(messages) || messages.length < 2) {
        return messages;
    }
    const updatedMessages = [...messages];
    let userMessagesModified = 0;
    for (let i = updatedMessages.length - 1; i >= 0; i--) {
        const originalMessage = updatedMessages[i];
        const content = originalMessage.content;
        const isUserMessage = ('getType' in originalMessage && originalMessage.getType() === 'human') ||
            ('role' in originalMessage && originalMessage.role === 'user');
        const hasArrayContent = Array.isArray(content);
        const needsCacheAdd = userMessagesModified < 2 &&
            isUserMessage &&
            (typeof content === 'string' || hasArrayContent);
        // Skip messages that don't need any work
        if (!needsCacheAdd && !hasArrayContent) {
            continue;
        }
        let workingContent;
        let modified = false;
        if (hasArrayContent) {
            // Single pass: clone blocks, strip cache markers and cache points,
            // find last text block index for cache insertion — all at once.
            const src = content;
            workingContent = [];
            let lastTextIndex = -1;
            for (let j = 0; j < src.length; j++) {
                const block = src[j];
                if (isCachePoint(block)) {
                    modified = true;
                    continue; // skip cache point blocks
                }
                const cloned = { ...block };
                if ('cache_control' in cloned) {
                    delete cloned.cache_control;
                    modified = true;
                }
                if ('type' in cloned && cloned.type === 'text') {
                    lastTextIndex = workingContent.length;
                }
                workingContent.push(cloned);
            }
            if (!modified && !needsCacheAdd) {
                continue; // nothing to strip and no cache to add
            }
            // Add cache control to the last text block for user messages
            if (needsCacheAdd && lastTextIndex >= 0) {
                workingContent[lastTextIndex].cache_control = {
                    type: 'ephemeral',
                };
                userMessagesModified++;
            }
        }
        else if (typeof content === 'string' && needsCacheAdd) {
            workingContent = [
                { type: 'text', text: content, cache_control: { type: 'ephemeral' } },
            ];
            userMessagesModified++;
        }
        else {
            continue;
        }
        updatedMessages[i] = cloneMessage(originalMessage, workingContent);
    }
    return updatedMessages;
}
/**
 * Checks if a content block is a cache point
 */
function isCachePoint(block) {
    return 'cachePoint' in block && !('type' in block);
}
function getMessageRole(message) {
    if (message instanceof messages.BaseMessage) {
        return message.getType();
    }
    if ('role' in message && typeof message.role === 'string') {
        return message.role;
    }
    return undefined;
}
function isCacheableConversationMessage(message) {
    const role = getMessageRole(message);
    return (role === 'human' || role === 'user' || role === 'ai' || role === 'assistant');
}
function isAssistantConversationMessage(message) {
    const role = getMessageRole(message);
    return role === 'ai' || role === 'assistant';
}
function hasCacheMarker(message) {
    return (Array.isArray(message.content) &&
        message.content.some((block) => 'cache_control' in block));
}
function addCacheControlToRecentMessages(messages, maxCachePoints, canUseMessage) {
    if (!Array.isArray(messages) ||
        messages.length === 0 ||
        maxCachePoints <= 0) {
        return messages;
    }
    const updatedMessages = [...messages];
    let cachePointsAdded = 0;
    for (let i = updatedMessages.length - 1; i >= 0; i--) {
        const originalMessage = updatedMessages[i];
        const content = originalMessage.content;
        const hasArrayContent = Array.isArray(content);
        const canAddCache = cachePointsAdded < maxCachePoints && canUseMessage(originalMessage);
        if (!canAddCache && !hasArrayContent) {
            continue;
        }
        let workingContent;
        let modified = false;
        if (hasArrayContent) {
            const src = content;
            workingContent = [];
            let lastNonEmptyTextIndex = -1;
            for (let j = 0; j < src.length; j++) {
                const block = src[j];
                if (isCachePoint(block)) {
                    modified = true;
                    continue;
                }
                const cloned = { ...block };
                if ('cache_control' in cloned) {
                    delete cloned.cache_control;
                    modified = true;
                }
                if ('type' in cloned && cloned.type === 'text') {
                    const text = cloned.text;
                    if (text != null && text.trim() !== '') {
                        lastNonEmptyTextIndex = workingContent.length;
                    }
                }
                workingContent.push(cloned);
            }
            if (canAddCache && lastNonEmptyTextIndex >= 0) {
                workingContent[lastNonEmptyTextIndex].cache_control = {
                    type: 'ephemeral',
                };
                cachePointsAdded++;
                modified = true;
            }
            if (!modified) {
                continue;
            }
        }
        else if (typeof content === 'string' &&
            content.trim() !== '' &&
            canAddCache) {
            workingContent = [
                { type: 'text', text: content, cache_control: { type: 'ephemeral' } },
            ];
            cachePointsAdded++;
        }
        else {
            continue;
        }
        updatedMessages[i] = cloneMessage(originalMessage, workingContent);
    }
    return updatedMessages;
}
function addCacheControlToStablePrefixMessages(messages, maxCachePoints) {
    const assistantMarked = addCacheControlToRecentMessages(messages, maxCachePoints, isAssistantConversationMessage);
    if (assistantMarked.some(hasCacheMarker)) {
        return assistantMarked;
    }
    return addCacheControlToRecentMessages(messages, maxCachePoints, isCacheableConversationMessage);
}
/**
 * Checks if a message's content has Anthropic cache_control fields.
 */
function hasAnthropicCacheControl(content) {
    for (let i = 0; i < content.length; i++) {
        if ('cache_control' in content[i])
            return true;
    }
    return false;
}
/**
 * Removes all Anthropic cache_control fields from messages
 * Used when switching from Anthropic to Bedrock provider
 * Returns a new array - only clones messages that require modification.
 */
function stripAnthropicCacheControl(messages) {
    if (!Array.isArray(messages)) {
        return messages;
    }
    const updatedMessages = [...messages];
    for (let i = 0; i < updatedMessages.length; i++) {
        const originalMessage = updatedMessages[i];
        const content = originalMessage.content;
        if (!Array.isArray(content) || !hasAnthropicCacheControl(content)) {
            continue;
        }
        const clonedContent = deepCloneContent(content);
        for (let j = 0; j < clonedContent.length; j++) {
            const block = clonedContent[j];
            if ('cache_control' in block) {
                delete block.cache_control;
            }
        }
        updatedMessages[i] = cloneMessage(originalMessage, clonedContent);
    }
    return updatedMessages;
}
/**
 * Checks if a message's content has Bedrock cachePoint blocks.
 */
function hasBedrockCachePoint(content) {
    for (let i = 0; i < content.length; i++) {
        if (isCachePoint(content[i]))
            return true;
    }
    return false;
}
/**
 * Removes all Bedrock cachePoint blocks from messages
 * Used when switching from Bedrock to Anthropic provider
 * Returns a new array - only clones messages that require modification.
 */
function stripBedrockCacheControl(messages) {
    if (!Array.isArray(messages)) {
        return messages;
    }
    const updatedMessages = [...messages];
    for (let i = 0; i < updatedMessages.length; i++) {
        const originalMessage = updatedMessages[i];
        const content = originalMessage.content;
        if (!Array.isArray(content) || !hasBedrockCachePoint(content)) {
            continue;
        }
        const clonedContent = deepCloneContent(content).filter((block) => !isCachePoint(block));
        updatedMessages[i] = cloneMessage(originalMessage, clonedContent);
    }
    return updatedMessages;
}
const BEDROCK_MESSAGE_TTL = process.env.BEDROCK_CACHE_MESSAGE_TTL === '1h' || process.env.BEDROCK_CACHE_MESSAGE_TTL === '5m'
    ? process.env.BEDROCK_CACHE_MESSAGE_TTL
    : '5m';
function bedrockCachePoint(ttl) {
    return { cachePoint: { type: 'default', ttl } };
}
/**
 * Rolling cache: strip any stale cache points, then place a SINGLE
 * cache point at the end of the last message. Bedrock auto-reads the longest cached
 * prefix, so one trailing point gives full incremental caching across the agent loop
 * and across turns. The static [tools+system] tier is cached separately by the system
 * cache point added in convertToConverseMessages. Returns a new array.
 * @param messages - The array of message objects.
 * @returns - A new array of message objects with the rolling cache point added.
 */
function addBedrockCacheControl(messages) {
    if (!Array.isArray(messages) || messages.length === 0) {
        return messages;
    }
    const updatedMessages = [...messages];
    for (let i = 0; i < updatedMessages.length; i++) {
        const message = updatedMessages[i];
        const type = 'getType' in message && typeof message.getType === 'function'
            ? message.getType()
            : (typeof message.role === 'string' ? message.role : undefined);
        if (type === 'system') {
            updatedMessages[i] = sanitizeBedrockSystemMessage(message);
            continue;
        }
        const content = message.content;
        if (Array.isArray(content) && content.some((block) => isCachePoint(block) || 'cache_control' in block)) {
            const cleaned = content.filter((block) => !isCachePoint(block)).map((block) => {
                const cloned = { ...block };
                delete cloned.cache_control;
                return cloned;
            });
            updatedMessages[i] = cloneMessage(message, cleaned);
        }
    }
    const lastIndex = updatedMessages.length - 1;
    const last = updatedMessages[lastIndex];
    const content = last.content;
    if (typeof content === 'string') {
        if (content !== '') {
            updatedMessages[lastIndex] = cloneMessage(last, [{ type: _enum.ContentTypes.TEXT, text: content }, bedrockCachePoint(BEDROCK_MESSAGE_TTL)]);
        }
    }
    else if (Array.isArray(content)) {
        const blocks = content.filter((block) => !isCachePoint(block)).map((block) => ({ ...block }));
        blocks.push(bedrockCachePoint(BEDROCK_MESSAGE_TTL));
        updatedMessages[lastIndex] = cloneMessage(last, blocks);
    }
    logBedrockCacheApply(messages, updatedMessages);
    return updatedMessages;
}

exports.addBedrockCacheControl = addBedrockCacheControl;
exports.addCacheControl = addCacheControl;
exports.addCacheControlToStablePrefixMessages = addCacheControlToStablePrefixMessages;
exports.stripAnthropicCacheControl = stripAnthropicCacheControl;
exports.stripBedrockCacheControl = stripBedrockCacheControl;
//# sourceMappingURL=cache.cjs.map
