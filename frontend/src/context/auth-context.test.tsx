import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClientProvider } from "@tanstack/react-query";

import { AuthProvider } from "./auth-context";
import { cacheJobSearchResponse, getCachedJobSearchResponse } from "@/lib/api";
import { createTestQueryClient } from "../test-utils";

let authListener: ((event: string, session: any) => void) | null = null;

vi.mock("@/lib/supabase", () => ({
  supabase: {
    auth: {
      getSession: vi.fn(() =>
        Promise.resolve({ data: { session: { user: { id: "user-a" } } }, error: null }),
      ),
      onAuthStateChange: vi.fn((cb) => {
        authListener = cb;
        return { data: { subscription: { unsubscribe: vi.fn() } } };
      }),
      signOut: vi.fn(),
      signInWithOAuth: vi.fn(),
    },
  },
}));

const jobs = (company: string) => ({
  query_role: "Backend Engineer",
  user_location_preference: "Remote",
  total_jobs_fetched: 1,
  jobs: [{ job_id: "1", company } as any],
});

describe("AuthProvider cache isolation", () => {
  beforeEach(() => {
    authListener = null;
    window.localStorage.clear();
  });

  it("clears cached data when a different user signs in in the same tab", async () => {
    const qc = createTestQueryClient();
    render(
      <QueryClientProvider client={qc}>
        <AuthProvider>
          <div />
        </AuthProvider>
      </QueryClientProvider>,
    );
    await waitFor(() => expect(authListener).not.toBeNull());
    act(() => authListener!("SIGNED_IN", { user: { id: "user-a" } }));

    // User A's data is cached.
    qc.setQueryData(["pathway-latest", "user-a", null], { pathway: "A" });
    cacheJobSearchResponse(jobs("A Corp"));

    // Same user refreshing the token keeps the cache.
    act(() => authListener!("TOKEN_REFRESHED", { user: { id: "user-a" } }));
    expect(getCachedJobSearchResponse()?.jobs[0].company).toBe("A Corp");
    expect(qc.getQueryData(["pathway-latest", "user-a", null])).toBeTruthy();

    // Sign out, then user B signs in.
    act(() => authListener!("SIGNED_OUT", null));
    act(() => authListener!("SIGNED_IN", { user: { id: "user-b" } }));

    expect(getCachedJobSearchResponse()).toBeUndefined();
    expect(qc.getQueryCache().getAll()).toHaveLength(0);
  });
});
