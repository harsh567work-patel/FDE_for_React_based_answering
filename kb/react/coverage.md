# React Knowledge Base Coverage Plan

- **Technology**: React
- **Target Version**: `19.3` (per [React Versions](https://react.dev/versions) — "Latest version: 19.3")
- **Official TOCs Inspected**:
  - [React Reference Overview](https://react.dev/reference/react)
  - [Quick Start / Learn React](https://react.dev/learn)
  - [React Versions](https://react.dev/versions)
- **Evaluation Alignment**: [eval/questions.json](file:///d:/fde_for_interprises/eval/questions.json) (`react-01` through `react-10`)
- **Status**: Pending user approval (Step 1)

---

## Proposed Topics to Cover (One Markdown File Per Topic)

### 1. Core State, Effect & Ref Hooks (`react`)
| Topic Slug | Official Source Path (`react.dev`) | Eval Questions | Priority |
|---|---|---|---|
| `usestate` | `/reference/react/useState` | `react-02` | High |
| `usereducer` | `/reference/react/useReducer` | `react-05` | High |
| `usecontext` | `/reference/react/useContext` | `react-05` | High |
| `useeffect` | `/reference/react/useEffect` | `react-03` | High |
| `uselayouteffect` | `/reference/react/useLayoutEffect` | — | Medium |
| `useref` | `/reference/react/useRef` | `react-06` | High |
| `useimperativehandle` | `/reference/react/useImperativeHandle` | — | Low |

### 2. Performance, Concurrency & Form/Action Hooks (`react` & `react-dom`)
| Topic Slug | Official Source Path (`react.dev`) | Eval Questions | Priority |
|---|---|---|---|
| `usememo` | `/reference/react/useMemo` | `react-01` | High |
| `usecallback` | `/reference/react/useCallback` | `react-01` | High |
| `usetransition` | `/reference/react/useTransition` | — | Medium |
| `usedeferredvalue` | `/reference/react/useDeferredValue` | — | Medium |
| `useactionstate` | `/reference/react/useActionState` | `react-10` | High |
| `useoptimistic` | `/reference/react/useOptimistic` | — | Medium |
| `useformstatus` | `/reference/react-dom/hooks/useFormStatus` | `react-10` | High |
| `useid` | `/reference/react/useId` | — | Low |
| `usesyncexternalstore` | `/reference/react/useSyncExternalStore` | — | Low |

### 3. Built-in Components & Core APIs (`react`)
| Topic Slug | Official Source Path (`react.dev`) | Eval Questions | Priority |
|---|---|---|---|
| `fragment` | `/reference/react/Fragment` | — | Medium |
| `strictmode` | `/reference/react/StrictMode` | `react-03` | High |
| `suspense` | `/reference/react/Suspense` | `react-09` | High |
| `lazy` | `/reference/react/lazy` | `react-09` | High |
| `memo` | `/reference/react/memo` | `react-01` | Medium |
| `createcontext` | `/reference/react/createContext` | `react-05` | High |
| `starttransition` | `/reference/react/startTransition` | — | Low |
| `use` | `/reference/react/use` | — | Medium |

### 4. React DOM Components & Client APIs (`react-dom`)
| Topic Slug | Official Source Path (`react.dev`) | Eval Questions | Priority |
|---|---|---|---|
| `common-components` | `/reference/react-dom/components/common` | `react-08` | High |
| `form-and-inputs` | `/reference/react-dom/components/form`, `/reference/react-dom/components/input` | `react-10` | Medium |
| `createportal` | `/reference/react-dom/createPortal` | — | Medium |
| `createroot` | `/reference/react-dom/client/createRoot` | — | Medium |

### 5. Rules of React & Core Architecture Guides (`/reference/rules`, `/learn`)
| Topic Slug | Official Source Path (`react.dev`) | Eval Questions | Priority |
|---|---|---|---|
| `rules-of-hooks` | `/reference/rules/rules-of-hooks` | `react-04` | High |
| `components-and-hooks-must-be-pure` | `/reference/rules/components-and-hooks-must-be-pure` | — | Medium |
| `passing-props-to-a-component` | `/learn/passing-props-to-a-component` | `react-08` | Medium |
| `rendering-lists` | `/learn/rendering-lists` | `react-07` | High |
| `preserving-and-resetting-state` | `/learn/preserving-and-resetting-state` | `react-07` | Medium |
| `you-might-not-need-an-effect` | `/learn/you-might-not-need-an-effect` | `react-03` | High |
| `reusing-logic-with-custom-hooks` | `/learn/reusing-logic-with-custom-hooks` | — | Medium |

### 6. React Server Components & Directives (`/reference/rsc`)
| Topic Slug | Official Source Path (`react.dev`) | Eval Questions | Priority |
|---|---|---|---|
| `server-components` | `/reference/rsc/server-components` | — | Medium |
| `server-functions` | `/reference/rsc/server-functions` | — | Medium |
| `use-client-and-use-server` | `/reference/rsc/use-client`, `/reference/rsc/use-server` | — | Medium |

---

## Explicitly Excluded / Deferred (Unless Requested)
- Legacy React APIs (`/reference/react/legacy`: `Component`, `PureComponent`, `forwardRef`, `Children`, `cloneElement`, `createElement`, `createRef`, `isValidElement`)
- Experimental APIs (`experimental_taintObjectReference`, `experimental_taintUniqueValue`, `react-devtools-cdt-mcp`)
- React Compiler configuration & directives (`/reference/react-compiler/*`)
- Low-level Server/Static streaming APIs (`/reference/react-dom/server/*`, `/reference/react-dom/static/*`)
- Minor/specialized hooks & components (`useDebugValue`, `useInsertionEffect`, `useEffectEvent`, `Profiler`, `Activity`, `ViewTransition`, `flushSync`, resource preloading APIs)

---

## Proposed Execution Order (After Approval)
1. Collect & score sources (`kb/react/sources.json`) starting with **High** priority topics covering `react-01`..`react-10`.
2. Curate and verify one topic Markdown file at a time (`kb/react/<topic>.md`), executing every code example in an isolated directory without `.env` access.
3. Repeat Step 1 onward for **FastAPI** (`kb/fastapi/coverage.md`).
