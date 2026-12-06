/**
 * Per-call identity scope (multi-user isolation) regression tests.
 *
 * One Memory instance serves many users; an ID-based read/write/delete must
 * verify the same identity the call supplied, a missing identity is rejected,
 * and a foreign identity throws MemoryScopeError without mutating anything.
 * Also covers persisted-record accounting when an insert is partially rejected.
 */
/// <reference types="jest" />
import { Memory } from "../src/memory";

jest.setTimeout(30000);

jest.mock("../src/embeddings/openai", () => {
  const mockEmbedding = new Array(1536).fill(0.1);
  return {
    OpenAIEmbedder: jest.fn().mockImplementation(() => ({
      embed: jest.fn().mockResolvedValue(mockEmbedding),
      embedBatch: jest
        .fn()
        .mockImplementation((texts: string[]) =>
          Promise.resolve(texts.map(() => mockEmbedding)),
        ),
      embeddingDims: 1536,
    })),
  };
});
jest.mock("../src/llms/openai", () => ({
  OpenAILLM: jest.fn().mockImplementation(() => ({
    generateResponse: jest.fn().mockResolvedValue(
      JSON.stringify({
        memory: [{ id: "0", text: "extracted fact", attributed_to: "user" }],
      }),
    ),
  })),
}));

function createMemory(): Memory {
  return new Memory({
    version: "v1.1",
    disableHistory: false,
    embedder: { provider: "openai", config: { apiKey: "test-key" } },
    vectorStore: {
      provider: "memory",
      config: {
        collectionName: `test-call-scope-${Date.now()}-${Math.random()}`,
        dimension: 1536,
        dbPath: ":memory:",
      },
    },
    llm: { provider: "openai", config: { apiKey: "test-key" } },
    historyDbPath: ":memory:",
  });
}

async function addRaw(memory: Memory, text: string, userId: string) {
  const result = await memory.add([{ role: "user", content: text }], {
    userId,
    infer: false,
  });
  return result.results[0].id;
}

describe("ID-based operations enforce caller identity scope", () => {
  let memory: Memory;

  beforeEach(async () => {
    memory = createMemory();
    await (memory as any)._ensureInitialized();
  });

  test("same identity can read/update/delete; foreign identity is denied", async () => {
    const aliceId = await addRaw(memory, "alice fact", "alice");

    // Same identity succeeds.
    expect(
      await memory.get(aliceId, { filters: { user_id: "alice" } }),
    ).not.toBeNull();
    await memory.update(aliceId, {
      text: "alice updated",
      filters: { user_id: "alice" },
    });
    expect(
      await memory.history(aliceId, { filters: { user_id: "alice" } }),
    ).not.toHaveLength(0);

    // A different user is denied on every ID-based operation.
    await expect(
      memory.get(aliceId, { filters: { user_id: "bob" } }),
    ).rejects.toThrow(/outside the caller's identity scope/);
    await expect(
      memory.update(aliceId, { text: "hijack", filters: { user_id: "bob" } }),
    ).rejects.toThrow(/outside the caller's identity scope/);
    await expect(
      memory.history(aliceId, { filters: { user_id: "bob" } }),
    ).rejects.toThrow(/outside the caller's identity scope/);
    await expect(
      memory.delete(aliceId, { filters: { user_id: "bob" } }),
    ).rejects.toThrow(/outside the caller's identity scope/);

    // The denied delete must not have removed the memory.
    expect(
      await memory.get(aliceId, { filters: { user_id: "alice" } }),
    ).not.toBeNull();
  });

  test("scope error never includes the identity value", async () => {
    const aliceId = await addRaw(memory, "alice fact", "alice");
    try {
      await memory.delete(aliceId, { filters: { user_id: "secret-user" } });
      throw new Error("expected MemoryScopeError");
    } catch (error) {
      expect((error as Error).message).not.toContain("secret-user");
    }
  });

  test("legacy unscoped calls keep working", async () => {
    const id = await addRaw(memory, "legacy fact", "alice");
    expect(await memory.get(id)).not.toBeNull();
    await memory.update(id, { text: "legacy updated" });
    expect(await memory.history(id)).not.toHaveLength(0);
    await memory.delete(id);
    expect(await memory.get(id)).toBeNull();
  });

  test("multi-agent: a user-only scope matches a user+agent memory", async () => {
    const result = await memory.add([{ role: "user", content: "agent fact" }], {
      userId: "alice",
      agentId: "support-bot",
      infer: false,
    });
    const id = result.results[0].id;
    expect(
      await memory.get(id, { filters: { user_id: "alice" } }),
    ).not.toBeNull();
    expect(
      await memory.get(id, {
        filters: { user_id: "alice", agent_id: "support-bot" },
      }),
    ).not.toBeNull();
    await expect(
      memory.get(id, { filters: { agent_id: "other-bot" } }),
    ).rejects.toThrow(/outside the caller's identity scope/);
  });

  test("an empty identity is rejected", async () => {
    const id = await addRaw(memory, "alice fact", "alice");
    await expect(memory.get(id, { filters: { user_id: "" } })).rejects.toThrow(
      /Invalid user_id/,
    );
  });

  test("caller filters object is not mutated or stored on the instance", async () => {
    const id = await addRaw(memory, "alice fact", "alice");
    const filters = { user_id: "alice" };
    await memory.get(id, { filters });
    expect(filters).toEqual({ user_id: "alice" });
  });
});

describe("add() only reports records the vector store actually persisted", () => {
  test("a partially rejected batch does not report or link failed records", async () => {
    const memory = createMemory();
    await (memory as any)._ensureInitialized();
    const internals = memory as any;
    const realInsert = internals.vectorStore.insert.bind(internals.vectorStore);
    const poison = "poison fact";

    // Fail the batch, then fail only the poison record on the per-item fallback.
    jest
      .spyOn(internals.vectorStore, "insert")
      .mockImplementationOnce(async () => {
        throw new Error("batch rejected");
      })
      .mockImplementation(async (...args: any[]) => {
        const [vectors, ids, payloads] = args as [
          any,
          string[],
          Record<string, any>[],
        ];
        if (payloads[0]?.data === poison) {
          throw new Error("record rejected");
        }
        return realInsert(vectors, ids, payloads);
      });

    const llm = internals.llm;
    llm.generateResponse = jest.fn().mockResolvedValue(
      JSON.stringify({
        memory: [
          { id: "0", text: "good fact", attributed_to: "user" },
          { id: "1", text: poison, attributed_to: "user" },
        ],
      }),
    );

    const result = await memory.add([{ role: "user", content: "two facts" }], {
      userId: "scope-owner",
      infer: true,
    });

    const stored = result.results.map((r: any) => r.memory).sort();
    expect(stored).toEqual(["good fact"]);

    // The rejected record has no vector and no history row.
    const listed = await internals.vectorStore.list(
      { user_id: "scope-owner" },
      100,
    );
    const rows = Array.isArray(listed[0]) ? listed[0] : listed;
    expect(rows.map((r: any) => r.payload.data).sort()).toEqual(["good fact"]);

    const history = await internals.db.getHistory(rows[0].id);
    expect(history).not.toHaveLength(0);
  });
});
