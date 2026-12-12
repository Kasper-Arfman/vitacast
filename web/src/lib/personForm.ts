// The script side of components/PersonForm.astro: keeps each slider and its number box in step,
// paints the sliders' filled part, lays out the optional sliders' "not provided" spot, and reads
// the values. onChange is called (at most once per animation frame) whenever a value changes.

export type Sex = "Female" | "Male";

export interface FormValues {
  age?: number;      // undefined: not provided (only when the age is optional)
  sex?: Sex;
  income?: number;   // household income / poverty line, 0-5
  year: number;      // the calendar year you are alive in
}

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

/** The thumb's position as a fraction, for the CSS fill (--f). */
function paint(el: HTMLInputElement) {
  el.style.setProperty("--f", String((+el.value - +el.min) / (+el.max - +el.min)));
}

export function personForm(currentYear: number, onChange: () => void) {
  let pending = false;
  const schedule = () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; onChange(); });
  };

  const ageSlider = $<HTMLInputElement>("age-slider"), ageInput = $<HTMLInputElement>("age");
  const aliveSlider = $<HTMLInputElement>("alive-slider"), aliveInput = $<HTMLInputElement>("alive");
  const incomeSlider = $<HTMLInputElement>("income-slider"), incomeInput = $<HTMLInputElement>("income");
  const optional = (box: HTMLInputElement) => box.closest(".field")!.classList.contains("optional");

  // A required slider: moving it fills the box; the box is read (and clamped) on render
  for (const [slider, box] of [[ageSlider, ageInput], [aliveSlider, aliveInput]] as const) {
    if (optional(box)) continue;
    slider.addEventListener("input", () => { box.value = slider.value; schedule(); });
    box.addEventListener("change", schedule);
  }
  $("sex").addEventListener("change", schedule);
  $("now-mark").addEventListener("click", () => { aliveInput.value = String(currentYear); schedule(); });

  // An optional slider: its left end (below 0) = not provided, snapped there with the box
  // emptied; just below 0 counts as 0. Values snap to the box's step (the slider itself is
  // step="any", since its minimum moves with its width). Typing moves the slider; an empty box
  // = not provided.
  const optionals = [[ageSlider, ageInput], [incomeSlider, incomeInput]].filter(([, box]) => optional(box));
  for (const [slider, box] of optionals) {
    const step = +box.step || 1;
    slider.addEventListener("input", () => {
      const v = +slider.value, none = +slider.min;
      if (v < none / 2) { slider.value = String(none); box.value = ""; }
      else { const r = Math.max(Math.round(v / step) * step, 0); box.value = String(+r.toFixed(2)); slider.value = String(r); }
      schedule();
    });
    box.addEventListener("input", () => {
      slider.value = box.value.trim() === "" ? slider.min : box.value;
      schedule();
    });
  }

  // Layout of an optional slider: the "not provided" spot centred above its label, and 0 where
  // the label ends, so the gaps left and right of the spot are equal. In pixels, so it depends
  // on the slider's width: the minimum (the spot) is set from it, and the marks placed from that.
  function layout() {
    for (const [slider, box] of optionals) {
      const wrap = slider.parentElement!, label = wrap.querySelector<HTMLElement>(".none-mark")!;
      const half = label.offsetWidth / 2;                  // spot centre to the label's end
      wrap.style.setProperty("--pad", `${Math.max(half - 8, 0)}px`);
      const travel = slider.clientWidth - 16;              // the thumb centre's range
      if (travel <= half) continue;
      const max = +slider.max, min = -max * half / (travel - half);
      slider.min = String(min);
      if (box.value.trim() === "") slider.value = String(min);
      slider.style.setProperty("--zero", String(half / travel));
      wrap.querySelectorAll<HTMLElement>(".now[data-v]").forEach((m) =>
        m.style.setProperty("--f", String((+m.dataset.v! - min) / (max - min))));
      paint(slider);
    }
  }
  layout();
  window.addEventListener("resize", layout);

  /** The current values, with the boxes clamped and the sliders put in step. */
  function read(): FormValues {
    const clamp = (box: HTMLInputElement, v: number) => Math.min(Math.max(v, +box.min), +box.max);
    const optionalValue = (slider: HTMLInputElement, box: HTMLInputElement, round: boolean) => {
      const raw = box.value.trim();
      const v = raw === "" || !Number.isFinite(+raw) ? undefined : clamp(box, round ? Math.round(+raw) : +raw);
      box.closest(".field")!.classList.toggle("off", v === undefined);
      if (v !== undefined) slider.value = String(v);
      paint(slider);
      return v;
    };
    let age: number | undefined;
    if (optional(ageInput)) age = optionalValue(ageSlider, ageInput, true);
    else {
      age = clamp(ageInput, Math.round(+ageInput.value || 0));
      ageSlider.value = ageInput.value = String(age);
      paint(ageSlider);
    }
    const year = clamp(aliveInput, Math.round(+aliveInput.value || currentYear));
    aliveSlider.value = aliveInput.value = String(year);
    paint(aliveSlider);
    const income = optionalValue(incomeSlider, incomeInput, false);
    const sex = document.querySelector<HTMLInputElement>('input[name="sex"]:checked')?.value || undefined;
    return { age, sex: sex as Sex | undefined, income, year };
  }

  return { read, schedule };
}
