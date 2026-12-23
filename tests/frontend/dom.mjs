// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

// A small DOM and a stand-in controller for tests that use a page like an
// operator; not a test file itself. The DOM reads only what the UI writes:
// well-formed markup with double-quoted attributes, and selectors made of a
// tag, id, class, attribute and :checked. Any other selector is an error.

const TOKENS = /<!--[^]*?-->|<!doctype[^>]*>|<(\/?)([\w-]+)((?:\s+[\w-]+(?:="[^"]*")?)*)\s*\/?>|([^<]+)/gi;
const VOID_TAGS = new Set(["br", "input", "link", "meta"]);
const ENTITIES = { "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#039;": "'", "&amp;": "&" };

const decode = (text) => text.replace(/&[#\w]+;/g, (entity) => ENTITIES[entity] ?? entity);
const camelCase = (name) => name.replace(/-(\w)/g, (_, letter) => letter.toUpperCase());

class Element {
  constructor(tag, attributes = {}) {
    this.tagName = tag.toUpperCase();
    this.attributes = attributes;
    this.id = attributes.id ?? "";
    this.type = attributes.type ?? "";
    this.checked = "checked" in attributes;
    this.disabled = "disabled" in attributes;
    this.hidden = "hidden" in attributes;
    this.style = {};
    this.dataset = Object.fromEntries(Object.entries(attributes)
      .filter(([name]) => name.startsWith("data-")).map(([name, value]) => [camelCase(name.slice(5)), value]));
    this.children = [];
    this.listeners = [];
    const classes = new Set((attributes.class ?? "").split(" "));
    this.classList = {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      contains: (name) => classes.has(name),
      toggle: (name, on) => (on ? classes.add(name) : classes.delete(name)),
    };
  }

  // What the user or a script entered, else what the markup says.
  get value() {
    if (this.entered !== undefined) return this.entered;
    if (this.type === "number" && Number.isNaN(Number(this.attributes.value))) return "";
    if (this.tagName !== "SELECT") return this.attributes.value ?? "";
    const options = this.querySelectorAll("option");
    const shown = options.find((option) => "selected" in option.attributes) ?? options[0];
    return shown?.attributes.value ?? shown?.textContent ?? "";
  }

  set value(text) { this.entered = String(text); }

  get textContent() { return this.children.map((child) => child.textContent ?? child).join(""); }

  set textContent(text) {
    this.children.forEach(detach);
    this.children = [String(text)];
  }

  get innerHTML() { return this.markup ?? ""; }

  set innerHTML(markup) {
    this.markup = markup;
    this.children.forEach(detach);
    this.children = [];
    let parent = this;
    for (const [, closing, tag, attributes, text] of markup.matchAll(TOKENS)) {
      if (text) parent.children.push(decode(text));
      else if (closing) parent = parent.parent;
      else if (tag) {
        const element = new Element(tag, Object.fromEntries(
          [...attributes.matchAll(/([\w-]+)(?:="([^"]*)")?/g)].map(([, name, value]) => [name, decode(value ?? "")]),
        ));
        element.parent = parent;
        parent.children.push(element);
        if (!VOID_TAGS.has(tag)) parent = element;
      }
    }
  }

  matches(selector) {
    return selector.split(",").some((path) => {
      const [own, ...ancestors] = path.trim().split(/\s+/).reverse();
      if (!this.matchesCompound(own)) return false;
      let element = this;
      return ancestors.every((part) => {
        do element = element.parent; while (element && !element.matchesCompound(part));
        return element;
      });
    });
  }

  matchesCompound(selector) {
    const parts = [...selector.matchAll(/^[\w-]+|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:="?([^"\]]*)"?)?\]|:checked/g)];
    if (parts.map(([part]) => part).join("") !== selector) throw new Error(`Unknown selector: ${selector}`);
    return parts.every(([part, id, className, name, value]) => {
      if (id) return this.id === id;
      if (className) return this.classList.contains(className);
      if (name) return name in this.attributes && (value === undefined || this.attributes[name] === value);
      return part === ":checked" ? this.checked : this.tagName === part.toUpperCase();
    });
  }

  closest(selector) { return this.matches(selector) ? this : this.parent?.closest(selector) ?? null; }

  contains(element) { return element === this || Boolean(element?.parent && this.contains(element.parent)); }

  querySelectorAll(selector) {
    return this.children.filter((child) => child instanceof Element)
      .flatMap((child) => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
  }

  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }

  replaceWith(element) {
    const { parent } = this;
    if (element === this) return;
    parent.children[parent.children.indexOf(this)] = element;
    detach(this);
    element.parent = parent;
  }

  append(element) { element.parent = this; this.children.push(element); }

  remove() {
    this.parent.children = this.parent.children.filter((child) => child !== this);
    detach(this);
  }

  setAttribute(name, value) { this.attributes[name] = value; }

  removeAttribute(name) { delete this.attributes[name]; }

  focus() {
    if (this.disabled || globalThis.document.focused === this) return;
    blur();
    globalThis.document.focused = this;
  }

  select() {}

  scrollIntoView() {}

  addEventListener(type, listener) { this.listeners.push([type, listener]); }

  dispatch(type, fields = {}) {
    const event = { type, target: this, preventDefault() {}, ...fields };
    for (let element = this; element; element = element.parent) {
      for (const [name, listener] of element.listeners) if (name === type) listener(event);
    }
  }

  click() {
    if (this.disabled) return;
    this.focus();
    this.dispatch("click");
  }
}

// Takes the focus away. A text field that was typed in sends its change event only then.
function blur() {
  const { document } = globalThis;
  const field = document.focused;
  document.focused = null;
  if (!field?.edited) return;
  field.edited = false;
  field.dispatch("change");
}

// A removed element loses the focus, and does not get it back when it returns.
function detach(node) {
  if (!(node instanceof Element)) return;
  if (node.contains(globalThis.document.focused)) blur();
  node.parent = null;
}

class Document extends Element {
  constructor() { super("#document"); }

  get activeElement() { return this.focused ?? null; }

  createElement(tag) { return new Element(tag); }
}

// Makes `markup` the current document and returns it.
export function openPage(markup) {
  const page = new Document();
  page.innerHTML = markup;
  page.body = page.querySelector("body") ?? page;
  Object.assign(globalThis, {
    window: globalThis,
    document: page,
    location: { hash: "" },
    history: { replaceState() {} },
    scrollTo() {},
    CSS: { escape: String },
  });
  return page;
}

// Types into a text field, or picks an option of a select.
export function enter(field, text) {
  field.focus();
  field.value = text;
  field.edited = field.tagName !== "SELECT";
  field.dispatch("input");
  if (!field.edited) field.dispatch("change");
}

export function check(box, checked) {
  box.checked = checked;
  box.dispatch("input");
  box.dispatch("change");
}

/* Answers the UI's requests from `routes`, which maps "POST /setup/scans" to a
 * payload or to a function of the request body. An Error answers 400. */
export function answerWith(routes) {
  const requests = [];
  globalThis.fetch = async (url, { method, body }) => {
    const route = `${method} ${url.replace("/api/v1", "")}`;
    const sent = body && JSON.parse(body);
    requests.push([route, sent]);
    const answer = typeof routes[route] === "function" ? await routes[route](sent) : routes[route];
    if (answer === undefined) throw new Error(`No answer for ${route}`);
    const failed = answer instanceof Error;
    const payload = failed ? { error: { code: "refused", message: answer.message, remediation: "Try again." } } : answer;
    return { ok: !failed, status: failed ? 400 : 200, text: async () => JSON.stringify(payload) };
  };
  return requests;
}

// Lets every answered request run to its end.
export function settle() {
  return new Promise((resolve) => { setImmediate(resolve); });
}
