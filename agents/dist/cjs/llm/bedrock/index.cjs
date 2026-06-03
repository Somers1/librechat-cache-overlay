'use strict';

var crypto = require('crypto');
var aws = require('@langchain/aws');
var clientBedrockRuntime = require('@aws-sdk/client-bedrock-runtime');
var messages = require('@langchain/core/messages');
var outputs = require('@langchain/core/outputs');
var toolCache = require('./toolCache.cjs');
var message_inputs = require('./utils/message_inputs.cjs');
var message_outputs = require('./utils/message_outputs.cjs');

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
function rawMessageType(message) {
    return 'getType' in message && typeof message.getType === 'function'
        ? message.getType()
        : (typeof message.role === 'string' ? message.role : undefined);
}
function rawMessageSnapshot(message) {
    return {
        type: rawMessageType(message),
        content: message.content,
        tool_call_id: message.tool_call_id,
        tool_calls: message.tool_calls,
    };
}
function toolName(tool) {
    return tool?.toolSpec?.name ?? tool?.name ?? null;
}
function blockLabel(block) {
    if (block == null || typeof block !== 'object') {
        return typeof block;
    }
    if ('cachePoint' in block) {
        return `cachePoint:${block.cachePoint?.ttl ?? 'default'}`;
    }
    if ('toolResult' in block) {
        return `toolResult:${block.toolResult?.toolUseId ?? ''}`;
    }
    if ('toolUse' in block) {
        return `toolUse:${block.toolUse?.name ?? ''}:${block.toolUse?.toolUseId ?? ''}`;
    }
    if ('text' in block) {
        return `text:${String(block.text ?? '').length}`;
    }
    return Object.keys(block).sort()[0] ?? 'object';
}
function converseMessageSummary(message, index) {
    return {
        i: index,
        role: message.role,
        blocks: Array.isArray(message.content) ? message.content.map(blockLabel) : [],
        hash: shapeHash(message),
        bytes: shapeBytes(message),
    };
}
function cachePointLocations(converseSystem, converseMessages) {
    const systemLocations = converseSystem
        .map((block, blockIndex) => ({ block, blockIndex }))
        .filter(({ block }) => block && typeof block === 'object' && 'cachePoint' in block)
        .map(({ block, blockIndex }) => ({ where: 'system', block: blockIndex, ttl: block.cachePoint?.ttl ?? 'default' }));
    const messageLocations = converseMessages.flatMap((message, messageIndex) => Array.isArray(message.content)
        ? message.content
            .map((block, blockIndex) => ({ block, blockIndex }))
            .filter(({ block }) => block && typeof block === 'object' && 'cachePoint' in block)
            .map(({ block, blockIndex }) => ({
            where: 'message',
            message: messageIndex,
            block: blockIndex,
            ttl: block.cachePoint?.ttl ?? 'default',
            role: message.role,
        }))
        : []);
    return systemLocations.concat(messageLocations);
}
function logBedrockRequestShape({ modelId, params, rawMessages, converseMessages, converseSystem }) {
    if (!bedrockCacheShapeEnabled()) {
        return;
    }
    const tools = params?.toolConfig?.tools ?? [];
    const rawSnapshot = rawMessages.map(rawMessageSnapshot);
    const payload = { modelId, system: converseSystem, messages: converseMessages, toolConfig: params?.toolConfig ?? null };
    console.log(`[bedrock-cache-shape] ${JSON.stringify({
        modelHash: shapeHash(modelId),
        rawHash: shapeHash(rawSnapshot),
        systemHash: shapeHash(converseSystem),
        systemBytes: shapeBytes(converseSystem),
        toolHash: shapeHash(tools),
        toolCount: tools.length,
        toolNames: tools.map(toolName),
        messageHash: shapeHash(converseMessages),
        messageBytes: shapeBytes(converseMessages),
        messageCount: converseMessages.length,
        payloadHash: shapeHash(payload),
        cachePoints: cachePointLocations(converseSystem, converseMessages),
        messages: converseMessages.map(converseMessageSummary),
    })}`);
}

/**
 * Optimized ChatBedrockConverse wrapper that fixes content block merging for
 * streaming responses and adds support for latest @langchain/aws features:
 *
 * - Application Inference Profiles (PR #9129)
 * - Service Tiers (Priority/Standard/Flex) (PR #9785) - requires AWS SDK 3.966.0+
 *
 * Bedrock's `@langchain/aws` library does not include an `index` property on content
 * blocks (unlike Anthropic/OpenAI), which causes LangChain's `_mergeLists` to append
 * each streaming chunk as a separate array entry instead of merging by index.
 *
 * This wrapper takes full ownership of the stream by directly interfacing with the
 * AWS SDK client (`this.client`) and using custom handlers from `./utils/` that
 * include `contentBlockIndex` in response_metadata for every delta type. It then
 * promotes `contentBlockIndex` to an `index` property on each content block
 * (mirroring Anthropic's pattern) and strips it from metadata to avoid
 * `_mergeDicts` conflicts.
 *
 * When multiple content block types are present (e.g. reasoning + text), text deltas
 * are promoted from strings to array form with `index` so they merge correctly once
 * the accumulated content is already an array.
 */
class CustomChatBedrockConverse extends aws.ChatBedrockConverse {
    /**
     * Whether to insert Bedrock prompt cache checkpoints when available.
     */
    promptCache;
    /**
     * Application Inference Profile ARN to use instead of model ID.
     */
    applicationInferenceProfile;
    /**
     * Service tier for model invocation.
     */
    serviceTier;
    constructor(fields) {
        super(fields);
        this.promptCache = fields?.promptCache;
        this.applicationInferenceProfile = fields?.applicationInferenceProfile;
        this.serviceTier = fields?.serviceTier;
    }
    static lc_name() {
        return 'LibreChatBedrockConverse';
    }
    /**
     * Get the model ID to use for API calls.
     * Returns applicationInferenceProfile if set, otherwise returns this.model.
     */
    getModelId() {
        return this.applicationInferenceProfile ?? this.model;
    }
    /**
     * Override invocationParams to add serviceTier support.
     */
    invocationParams(options) {
        const baseParams = super.invocationParams(options);
        /** No toolConfig cache point: with the tools -> system prefix order, the system
         * cache point (added in convertToConverseMessages) already covers [tools + system]
         * in one breakpoint. Service tier from options or class setting. */
        const serviceTierType = options?.serviceTier ?? this.serviceTier;
        return {
            ...baseParams,
            serviceTier: serviceTierType ? { type: serviceTierType } : undefined,
        };
    }
    /**
     * Override _generateNonStreaming to use applicationInferenceProfile as modelId.
     * Uses the same model-swapping pattern as streaming for consistency.
     */
    async _generateNonStreaming(messages, options, runManager) {
        const originalModel = this.model;
        if (this.applicationInferenceProfile != null &&
            this.applicationInferenceProfile !== '') {
            this.model = this.applicationInferenceProfile;
        }
        try {
            return await super._generateNonStreaming(messages, options, runManager);
        }
        finally {
            this.model = originalModel;
        }
    }
    /**
     * Own the stream end-to-end so we have direct access to every
     * `contentBlockDelta.contentBlockIndex` from the AWS SDK.
     *
     * This replaces the parent's implementation which strips contentBlockIndex
     * from text and reasoning deltas, making it impossible to merge correctly.
     */
    async *_streamResponseChunks(messages$1, options, runManager) {
        const { converseMessages, converseSystem } = message_inputs.convertToConverseMessages(messages$1);
        const params = this.invocationParams(options);
        let { streamUsage } = this;
        if (options.streamUsage !== undefined) {
            streamUsage = options.streamUsage;
        }
        const modelId = this.getModelId();
        logBedrockRequestShape({ modelId, params, rawMessages: messages$1, converseMessages, converseSystem });
        const command = new clientBedrockRuntime.ConverseStreamCommand({
            modelId,
            messages: converseMessages,
            system: converseSystem,
            ...params,
        });
        const response = await this.client.send(command, {
            abortSignal: options.signal,
        });
        if (!response.stream) {
            return;
        }
        const seenBlockIndices = new Set();
        for await (const event of response.stream) {
            if (event.contentBlockStart != null) {
                const startChunk = message_outputs.handleConverseStreamContentBlockStart(event.contentBlockStart);
                if (startChunk != null) {
                    const idx = event.contentBlockStart.contentBlockIndex;
                    if (idx != null) {
                        seenBlockIndices.add(idx);
                    }
                    yield this.enrichChunk(startChunk, seenBlockIndices);
                }
            }
            else if (event.contentBlockDelta != null) {
                const deltaChunk = message_outputs.handleConverseStreamContentBlockDelta(event.contentBlockDelta);
                const idx = event.contentBlockDelta.contentBlockIndex;
                if (idx != null) {
                    seenBlockIndices.add(idx);
                }
                yield this.enrichChunk(deltaChunk, seenBlockIndices);
                await runManager?.handleLLMNewToken(deltaChunk.text, undefined, undefined, undefined, undefined, { chunk: deltaChunk });
            }
            else if (event.metadata != null) {
                if (process.env.BEDROCK_CACHE_LOG && event.metadata.usage) {
                    const u = event.metadata.usage;
                    const read = u.cacheReadInputTokens || 0, write = u.cacheWriteInputTokens || 0, fresh = u.inputTokens || 0, total = read + write + fresh;
                    console.log(`[bedrock-cache] hit=${total ? (100 * read / total).toFixed(1) : 0}% read=${read} write=${write} fresh=${fresh} details=${JSON.stringify(u.cacheDetails || [])}`);
                }
                yield message_outputs.handleConverseStreamMetadata(event.metadata, { streamUsage });
            }
            else if (event.contentBlockStop != null) {
                const stopIdx = event.contentBlockStop.contentBlockIndex;
                if (stopIdx != null) {
                    seenBlockIndices.add(stopIdx);
                }
            }
            else {
                yield new outputs.ChatGenerationChunk({
                    text: '',
                    message: new messages.AIMessageChunk({
                        content: '',
                        response_metadata: { ...event },
                    }),
                });
            }
        }
    }
    /**
     * Inject `index` on content blocks for proper merge behaviour, then strip
     * `contentBlockIndex` from response_metadata to prevent `_mergeDicts` conflicts.
     *
     * Text string content is promoted to array form only when the stream contains
     * multiple content block indices (e.g. reasoning at index 0, text at index 1),
     * ensuring text merges correctly with the already-array accumulated content.
     */
    enrichChunk(chunk, seenBlockIndices) {
        const message = chunk.message;
        if (!(message instanceof messages.AIMessageChunk)) {
            return chunk;
        }
        const metadata = message.response_metadata;
        const blockIndex = this.extractContentBlockIndex(metadata);
        const hasMetadataIndex = blockIndex != null;
        let content = message.content;
        let contentModified = false;
        if (Array.isArray(content) && blockIndex != null) {
            content = content.map((block) => typeof block === 'object' && !('index' in block)
                ? { ...block, index: blockIndex }
                : block);
            contentModified = true;
        }
        else if (typeof content === 'string' &&
            content !== '' &&
            blockIndex != null &&
            seenBlockIndices.size > 1) {
            content = [{ type: 'text', text: content, index: blockIndex }];
            contentModified = true;
        }
        if (!contentModified && !hasMetadataIndex) {
            return chunk;
        }
        const cleanedMetadata = hasMetadataIndex
            ? this.removeContentBlockIndex(metadata)
            : metadata;
        return new outputs.ChatGenerationChunk({
            text: chunk.text,
            message: new messages.AIMessageChunk({
                ...message,
                content,
                response_metadata: cleanedMetadata,
            }),
            generationInfo: chunk.generationInfo,
        });
    }
    /**
     * Extract `contentBlockIndex` from the top level of response_metadata.
     * Our custom handlers always place it at the top level.
     */
    extractContentBlockIndex(metadata) {
        if ('contentBlockIndex' in metadata &&
            typeof metadata.contentBlockIndex === 'number') {
            return metadata.contentBlockIndex;
        }
        return undefined;
    }
    removeContentBlockIndex(obj) {
        if (obj === null || obj === undefined) {
            return obj;
        }
        if (Array.isArray(obj)) {
            return obj.map((item) => this.removeContentBlockIndex(item));
        }
        if (typeof obj === 'object') {
            const cleaned = {};
            for (const [key, value] of Object.entries(obj)) {
                if (key !== 'contentBlockIndex') {
                    cleaned[key] = this.removeContentBlockIndex(value);
                }
            }
            return cleaned;
        }
        return obj;
    }
}

exports.CustomChatBedrockConverse = CustomChatBedrockConverse;
//# sourceMappingURL=index.cjs.map
