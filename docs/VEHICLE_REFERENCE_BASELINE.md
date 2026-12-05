# Changan UNI-S visual reference baseline

This file records the real-vehicle references used to guide the parametric scene. The target is the Russian-market Changan UNI-S / second-generation CS55 Plus (2024–2026), not the newer facelift unless a detail is explicitly marked.

## Reference set

1. **Exterior gallery, 2024–2026 model** — [Car.ms photo gallery](https://car.ms/en/photos/changan/uni_s/). Use the 2024–2026 section for front, side, rear three-quarter, rear, wheel, headlamp and rear-lamp proportions. The page also contains a separate 2025–2026 facelift section; do not mix those front/rear details into this model.
2. **Official model identity** — [Changan Russia: CS55 PLUS becomes UNI-S](https://changanauto.ru/about-us/news/changan-cs55-plus-perexodit-v-lineiku-uni-i-stanovitsia-uni-s), 20 January 2025.
3. **Manufacturer brochure** — [UNI-S 2025 brochure](https://uni-motors.ru/storage/model/booklet/uni/2025/%D0%9B%D0%B8%D1%81%D1%82%D0%BE%D0%B2%D0%BA%D0%B0%20UNI-S_2025.pdf). Use for the actual grille, front lighting, bumper and side accent design.
4. **CC0 rear-view photograph** — [2024 Changan UNI-S (LS4).jpg on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:2024_Changan_UNI-S_(LS4).jpg), author Throwawayacc222, CC0 1.0. This image may be copied/modified; its license is explicitly public-domain dedication.
5. **Official dealer rear three-quarter reference** — [UNI-S gallery image](https://avtoportret-changanauto.ru/images/550x350/uploads/gallery/UNI-S/6.JPG). Reference only; do not redistribute this photo in the application or repository without a license grant.

## Geometry rules derived from the references

- Treat front, side and rear views as separate constraints; a successful three-quarter render alone is insufficient.
- Preserve the high beltline, sloping rear roof/hatch transition, compact greenhouse, pronounced wheel arches and relatively long hood.
- The side glazing must be actual separate surfaces inside open apertures. It must not be a dark material region painted on a continuous body mesh.
- A-, B- and C-pillars must terminate at the beltline and roof/window frame; they must not float away from either surface.
- Keep the 2024–2026 lighting signature and grille distinct from the 2025–2026 facelift.
- Published baseline dimensions used by the generator: 4.515 m length, 1.865 m body width, 1.680 m height, 2.656 m wheelbase. These are envelope constraints, not proof of exact panel geometry.

## Licensing policy

Only the Wikimedia CC0 photograph is cleared for copying into project assets. Other gallery, dealer and manufacturer images are linked as visual references and must not be bundled or redistributed absent an explicit license. The Blender model remains an original parametric approximation; it is not OEM CAD.
